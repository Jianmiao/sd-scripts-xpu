const express = require('express');
const { spawn, execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const TOML = require('@iarna/toml');
const net = require('net');
const http = require('http');
const WebSocket = require('ws');

require('./lib/setup').runSetup();

const app = express();
const server = http.createServer(app);
const wss = new WebSocket.Server({ server });

// Parse CLI argument for port
const args = process.argv.slice(2);
const portArg = args.find(a => a.startsWith('--port='));
const DEFAULT_PORT = portArg
    ? parseInt(portArg.split('=')[1])
    : (parseInt(args[0]) || 3000);

// Paths
const ROOT_DIR = path.join(__dirname, '..');
const JOBS_DIR = path.join(__dirname, 'jobs');
const TEMPLATES_DIR = path.join(__dirname, 'templates');
const GLOBAL_CONFIG_PATH = path.join(__dirname, 'global_config.toml');
const UPLOAD_DIR = path.join(__dirname, 'public', 'uploads');
const ARCHITECTURES_PATH = path.join(__dirname, 'architectures.json');

// Load architecture registry
const ARCH_REGISTRY = JSON.parse(fs.readFileSync(ARCHITECTURES_PATH, 'utf8'));

// XPU-webui BEGIN: SDXL base-model scan dir default (t-21, configurable via global_config.toml [base_model_dirs])
const DEFAULT_SDXL_BASE_DIR = 'H:\\Stablediffusion模型\\stablediffusion';
// XPU-webui END

// Resolve architecture from a job config's network_module
function getArchForJob(jobConfig) {
    const netModule = jobConfig?.network_arguments?.network_module || '';
    for (const [archId, arch] of Object.entries(ARCH_REGISTRY.architectures)) {
        if (arch.network_modules.includes(netModule)) {
            return { id: archId, ...arch };
        }
    }
    // Check for architecture-specific training sections as fallback
    for (const [archId, arch] of Object.entries(ARCH_REGISTRY.architectures)) {
        if (arch.training_section && jobConfig[arch.training_section]) {
            return { id: archId, ...arch };
        }
    }
    // Default
    const defaultId = ARCH_REGISTRY.default_architecture;
    return { id: defaultId, ...ARCH_REGISTRY.architectures[defaultId] };
}

// Build model_arguments from registry + global config for a given architecture
function buildModelArgs(arch, globalConfig) {
    const modelArgs = {};
    for (const [configKey, pathDef] of Object.entries(arch.global_paths)) {
        modelArgs[pathDef.cli_flag] = globalConfig.model_paths?.[configKey] || '';
    }
    return modelArgs;
}

// Middleware
app.use(express.json({ limit: '50mb' }));
// XPU-webui BEGIN (2026-11-22): UI 静态文件禁缓存——前端文件迭代频繁，浏览器缓存旧
// app.js/index.html 会与新 CSS/HTML 混渲染出重叠面板（本次已实际发生一次）。
// 本地单用户工具，禁缓存零成本；api 已有 no-store，这里补齐静态部分。
app.use((req, res, next) => {
    if (!req.path.startsWith('/api/')) {
        res.set('Cache-Control', 'no-store');
    }
    next();
});
app.use(express.static(path.join(__dirname, 'public'), {
    setHeaders(res) { res.set('Cache-Control', 'no-store'); }
}));

// Ensure directories exist
if (!fs.existsSync(JOBS_DIR)) {
    fs.mkdirSync(JOBS_DIR, { recursive: true });
}
if (!fs.existsSync(UPLOAD_DIR)) {
    fs.mkdirSync(UPLOAD_DIR, { recursive: true });
}

// Ensure global config exists from template
const TEMPLATE_CONFIG_PATH = path.join(__dirname, 'global_config.template.toml');
if (!fs.existsSync(GLOBAL_CONFIG_PATH) && fs.existsSync(TEMPLATE_CONFIG_PATH)) {
    try {
        fs.copyFileSync(TEMPLATE_CONFIG_PATH, GLOBAL_CONFIG_PATH);
        console.log("Created global_config.toml from template.");
    } catch (e) {
        console.error("Failed to create global_config.toml from template:", e);
    }
}

// Track running processes
const runningJobs = new Map();

// WebSocket clients per job
const wsClients = new Map(); // jobName -> Set<ws>

// --- Helper Functions ---

function sanitizeName(name) {
    let safe = name.replace(/[<>:"/\\|?*]/g, '').trim();
    if (!safe) safe = 'job_' + Date.now();
    return safe;
}

function stripQuotes(p) {
    if (typeof p !== 'string') return p;
    return p.replace(/^['"]+|['"]+$/g, '');
}

function getJobPath(name) {
    return path.join(JOBS_DIR, sanitizeName(name));
}

function getGlobalConfig() {
    if (fs.existsSync(GLOBAL_CONFIG_PATH)) {
        try {
            const config = TOML.parse(fs.readFileSync(GLOBAL_CONFIG_PATH, 'utf8'));
            return config;
        } catch (err) {
            console.error('Failed to parse global config:', err.message);
        }
    }
    return {
        model_paths: {
            // Anima
            dit_path: '',
            qwen3_path: '',
            vae_path: '',
            // Lumina
            lumina_dit_path: '',
            gemma2_path: '',
            lumina_vae_path: ''
        },
        // XPU-webui BEGIN: base-model scan dirs fallback (t-21)
        base_model_dirs: {
            sdxl: DEFAULT_SDXL_BASE_DIR,
            anima: ''
        },
        // XPU-webui END
        venv_path: path.join(ROOT_DIR, 'venv')
    };
}

// Serve architecture registry to frontend
app.get('/api/architectures', (req, res) => {
    res.json(ARCH_REGISTRY);
});

// XPU-webui BEGIN: base-model listing for the job model-bar dropdown (t-21)
// GET /api/base-models?type=sdxl|anima[&field=dit|te|vae] → 扫描配置目录，返回 .safetensors 清单
// t-21 扩展需求②：field 指定字段对应的默认扫描目录（两种模型类型通用）——
//   te  → 全局 qwen3_path 所在目录（可被 base_model_dirs.anima_te / .te 覆盖）
//   vae → 全局 vae_path 所在目录（可被 base_model_dirs.anima_vae / .vae 覆盖）
//   dit / 无 field → Anima 用全局 dit_path 目录（base_model_dirs.anima 可覆盖），
//                    SDXL 用 base_model_dirs.sdxl
app.get('/api/base-models', (req, res) => {
    try {
        const type = req.query.type === 'sdxl' ? 'sdxl' : 'anima';
        const field = ['dit', 'te', 'vae'].includes(req.query.field) ? req.query.field : null;
        const globalConfig = getGlobalConfig();
        const dirsCfg = globalConfig.base_model_dirs || {};
        const mp = globalConfig.model_paths || {};
        const dirnameOf = key => {
            const p = stripQuotes(String(mp[key] || ''));
            return p ? path.dirname(p) : '';
        };
        let dir;
        if (field === 'te') {
            dir = dirsCfg.te || dirsCfg.anima_te || dirnameOf('qwen3_path');
        } else if (field === 'vae') {
            dir = dirsCfg.vae || dirsCfg.anima_vae || dirnameOf('vae_path');
        } else if (type === 'sdxl') {
            dir = dirsCfg.sdxl || DEFAULT_SDXL_BASE_DIR;
        } else {
            // Anima：默认用全局配置 dit_path 所在目录
            dir = dirsCfg.anima || dirnameOf('dit_path');
        }
        dir = stripQuotes(String(dir || '')).trim();
        let exists = false;
        let models = [];
        if (dir && fs.existsSync(dir) && fs.statSync(dir).isDirectory()) {
            exists = true;
            models = fs.readdirSync(dir, { withFileTypes: true })
                .filter(e => e.isFile() && e.name.toLowerCase().endsWith('.safetensors'))
                .map(e => ({ name: e.name, path: path.join(dir, e.name) }))
                .sort((a, b) => a.name.localeCompare(b.name, 'zh-Hans-CN'));
        }
        res.json({ type, field, dir, exists, models });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});
// XPU-webui END

// XPU-webui BEGIN: 任务头部路径字段「最近一次使用值」记忆（t-21 扩展需求③）
// 存放于同目录 last_used.json 而非 global_config.toml —— TOML.stringify 整文件重写
// 会丢失 TOML 注释，而本接口在每次保存任务时都会写，改用 JSON 零副作用。
// POST /api/last-used  body: { updates: { anima_dit_path: "...", sdxl_vae: "..." } }
// GET  /api/last-used → 当前记忆值（前端回填用）
// 只合并已知键；路径值统一 stripQuotes + trim。
const LAST_USED_PATH = path.join(__dirname, 'last_used.json');
const LAST_USED_KEYS = [
    'anima_dit_path', 'anima_qwen3_path', 'anima_vae_path',
    'sdxl_pretrained_model', 'sdxl_text_encoder', 'sdxl_vae'
];
const DEFAULT_LAST_USED = {
    anima_dit_path: '',
    anima_qwen3_path: '',
    anima_vae_path: '',
    sdxl_pretrained_model: '',
    sdxl_text_encoder: '',
    sdxl_vae: ''
};
function getLastUsed() {
    try {
        if (fs.existsSync(LAST_USED_PATH)) {
            const parsed = JSON.parse(fs.readFileSync(LAST_USED_PATH, 'utf8'));
            return { ...DEFAULT_LAST_USED, ...(parsed && typeof parsed === 'object' ? parsed : {}) };
        }
    } catch (err) {
        console.warn('Failed to read last_used.json:', err.message);
    }
    return { ...DEFAULT_LAST_USED };
}
app.get('/api/last-used', (req, res) => {
    try {
        res.json(getLastUsed());
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});
// XPU-webui BEGIN: 路径存在性批量检查（t-21 扩展需求④）
// POST /api/path-check  body: { paths: ["..."] } → { results: { "<path>": true|false } }
app.post('/api/path-check', (req, res) => {
    try {
        const paths = req.body && Array.isArray(req.body.paths) ? req.body.paths : [];
        const results = {};
        for (const p of paths.slice(0, 20)) {
            if (typeof p !== 'string' || !p.trim()) continue;
            const clean = stripQuotes(p).trim();
            if (!clean) continue;
            results[clean] = fs.existsSync(toNativePath(clean));
        }
        res.json({ results });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});
// XPU-webui END
app.post('/api/last-used', (req, res) => {
    try {
        const updates = req.body && req.body.updates;
        if (!updates || typeof updates !== 'object') {
            return res.status(400).json({ error: '缺少 updates 字段' });
        }
        const lu = getLastUsed();
        let changed = 0;
        for (const key of LAST_USED_KEYS) {
            if (typeof updates[key] === 'string') {
                lu[key] = stripQuotes(updates[key]).trim();
                changed++;
            }
        }
        if (changed > 0) {
            fs.writeFileSync(LAST_USED_PATH, JSON.stringify(lu, null, 2) + '\n', 'utf8');
        }
        res.json({ success: true, last_used: lu });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});
// XPU-webui END

app.get('/api/gpu/activity', (req, res) => {
    const activity = {};

    // Check running jobs (training/generation)
    for (const [name, job] of runningJobs.entries()) {
        if (job.gpuIds) {
            job.gpuIds.split(',').forEach(id => {
                const trimmed = id.trim();
                if (trimmed) {
                    activity[trimmed] = job.type === 'generation' ? 'sampling' : 'training';
                }
            });
        }
    }

    // Check persistent generation
    if (persistentGenProcess && persistentGenProcess.gpuIds) {
        persistentGenProcess.gpuIds.split(',').forEach(id => {
            const trimmed = id.trim();
            if (trimmed) activity[trimmed] = 'sampling';
        });
    }

    res.json(activity);
});

// Get GPU Information using nvidia-smi with Python fallback
async function getDetectedGPUs() {
    return new Promise((resolve) => {
        // 1. Try nvidia-smi
        const smi = spawn('nvidia-smi', ['--query-gpu=index,name,memory.total', '--format=csv,noheader']);
        let stdout = '';
        let stderr = '';

        smi.stdout.on('data', (data) => stdout += data);
        smi.stderr.on('data', (data) => stderr += data);

        smi.on('close', (code) => {
            if (code === 0 && stdout) {
                const gpus = stdout.trim().split('\n').map(line => {
                    const parts = line.split(',').map(s => s.trim());
                    if (parts.length < 3) return null;
                    return {
                        index: parseInt(parts[0]),
                        name: parts[1],
                        memory: parts[2]
                    };
                }).filter(g => g !== null);
                return resolve(gpus);
            }

            // 2. Fallback to Python (torch)
            console.warn("nvidia-smi failed, trying python fallback...");
            const globalConfig = getGlobalConfig();
            const venvPath = toNativePath(globalConfig.venv_path || path.join(ROOT_DIR, 'venv'));
            let pythonPath = 'python'; // Default
            if (process.platform === 'win32') {
                pythonPath = path.join(venvPath, 'Scripts', 'python.exe');
            } else {
                pythonPath = path.join(venvPath, 'bin', 'python');
            }

            if (!fs.existsSync(pythonPath)) {
                pythonPath = 'python';
            }

            const pyScript = [
                "import torch, json",
                "def probe():",
                "    devs = []",
                "    try:",
                "        if torch.cuda.is_available():",
                "            for i in range(torch.cuda.device_count()):",
                "                devs.append({'index': i, 'name': torch.cuda.get_device_name(i), 'memory': str(torch.cuda.get_device_properties(i).total_memory // 1024**2) + ' MiB'})",
                "    except Exception:",
                "        pass",
                "    try:",
                "        if not devs and hasattr(torch, 'xpu') and torch.xpu.is_available():",
                "            for i in range(torch.xpu.device_count()):",
                "                devs.append({'index': i, 'name': torch.xpu.get_device_name(i) + ' (XPU)', 'memory': str(torch.xpu.get_device_properties(i).total_memory // 1024**2) + ' MiB'})",
                "    except Exception:",
                "        pass",
                "    print(json.dumps(devs))",
                "probe()",
            ].join("\n");

            const pyProc = spawn(pythonPath, ['-c', pyScript]);
            let pyOut = '';
            let pyErr = '';

            pyProc.stdout.on('data', (data) => pyOut += data);
            pyProc.stderr.on('data', (data) => pyErr += data);

            pyProc.on('close', (pyCode) => {
                if (pyCode !== 0) {
                    console.error("Python GPU detection failed:", pyErr);
                    return resolve([]);
                }
                try {
                    const gpus = JSON.parse(pyOut.trim());
                    resolve(gpus);
                } catch (e) {
                    console.error("Failed to parse Python GPU output:", e);
                    resolve([]);
                }
            });
        });

        smi.on('error', (err) => {
            // Silently fail to fallback
        });
    });
}

function getDefaultConfig() {
    const templatePath = path.join(TEMPLATES_DIR, 'config_template.toml');
    if (fs.existsSync(templatePath)) {
        try {
            return { config: TOML.parse(fs.readFileSync(templatePath, 'utf8')), useFallback: false };
        } catch (err) {
            console.error('Config template parse error:', err.message);
        }
    }
    return {
        config: {
            training_arguments: {
                output_name: 'my_anima_lora',
                learning_rate: 5e-5,
                max_train_epochs: 20,
                mixed_precision: 'bf16'
            },
            network_arguments: {
                network_module: 'networks.lora_anima',
                network_dim: 16,
                network_alpha: 16
            }
        },
        useFallback: true
    };
}

function getDefaultDataset() {
    const templatePath = path.join(TEMPLATES_DIR, 'dataset_template.toml');
    if (fs.existsSync(templatePath)) {
        try {
            return TOML.parse(fs.readFileSync(templatePath, 'utf8'));
        } catch (err) {
            console.error('Dataset template parse error:', err.message);
        }
    }
    return {
        general: { enable_bucket: true },
        datasets: [{ resolution: [1536, 1536], batch_size: 4, caption_extension: '.txt', subsets: [{ image_dir: '', num_repeats: 1 }] }]
    };
}

// Startup validation
(function validateTemplates() {
    const configTemplate = path.join(TEMPLATES_DIR, 'config_template.toml');
    const datasetTemplate = path.join(TEMPLATES_DIR, 'dataset_template.toml');
    [configTemplate, datasetTemplate].forEach(f => {
        if (fs.existsSync(f)) {
            try {
                TOML.parse(fs.readFileSync(f, 'utf8'));
                console.log(`Template validated: ${path.basename(f)}`);
            } catch (err) {
                console.error(`Template error in ${path.basename(f)}: ${err.message}`);
            }
        } else {
            console.warn(`Template not found: ${path.basename(f)}`);
        }
    });
})();

function broadcastLog(jobName, message) {
    const clients = wsClients.get(jobName);
    if (clients) {
        const data = JSON.stringify({ job: jobName, type: 'log', data: message });
        clients.forEach(ws => {
            if (ws.readyState === WebSocket.OPEN) {
                ws.send(data);
            }
        });
    }
}

function broadcastStatus(jobName, status) {
    const clients = wsClients.get(jobName);
    if (clients) {
        const data = JSON.stringify({ job: jobName, type: 'status', data: status });
        clients.forEach(ws => {
            if (ws.readyState === WebSocket.OPEN) {
                ws.send(data);
            }
        });
    }
}

// XPU-webui BEGIN: 打标任务管理器（t-22）——包装 tools/caption_images.py（llama.cpp Vulkan 批量打标）
// 单实例状态机（idle/running/stopping）：同一时间最多一个打标进程。
// 进度推送：日志行经 broadcastLog(CAPTION_JOB) 走既有 WS 机制实时下发；
// GET /api/caption/status 作为轮询兜底（500ms）同步进度 N/M 与统计。
const CAPTION_JOB = '__caption__'; // WS 伪任务频道名（不与真实任务名冲突）
const CAPTION_LOG_MAX = 1000;      // 内存日志缓冲上限（行）
const CAPTION_IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp']);
const CAPTION_LLAMA_DIR = path.join(ROOT_DIR, 'tools', 'llama');
const CAPTION_MODEL_NAME = 'Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf';
const CAPTION_MMPROJ_NAME = 'mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf';
const CAPTION_TMP_DIR = path.join(ROOT_DIR, '.collab', 'tmp');
const CAPTION_SCRIPT_PATH = path.join(ROOT_DIR, 'tools', 'caption_images.py');
// 英文 booru tag 走包内 WD14（wd-swinv2-v3 ONNX + onnxruntime CPU），不再依赖 llama 运行时
const CAPTION_WD14_SCRIPT = path.join(ROOT_DIR, 'tools', 'wd14_caption.py');
const CAPTION_WD14_DIR = path.join(ROOT_DIR, 'models', 'tagger', 'wd-swinv2-v3');
const CAPTION_WD14_MODEL = path.join(CAPTION_WD14_DIR, 'model.onnx');
const CAPTION_WD14_TAGS = path.join(CAPTION_WD14_DIR, 'selected_tags.csv');

const captionManager = {
    state: 'idle',            // idle | running | stopping
    proc: null,
    pid: null,
    startedAt: null,
    logBuffer: [],            // 最近 CAPTION_LOG_MAX 行（已去 \r\n 的整行）
    rawTail: '',              // 尚未凑成整行的残余半行
    totalLines: 0,
    progress: { done: 0, total: null },
    stats: null,              // [stats] 成功 X / 失败 Y / 总耗时 ... 汇总行
    exitCode: null,
    args: null,               // 启动参数快照（回显用）
    stoppedByUser: false,
    logStream: null,
};

function getCaptionPythonCmd() {
    // 与 lib/setup.js getPythonCmd 同语义（优先 venv 内 python），但额外尊重
    // global_config.toml 的 venv_path；caption_images.py 纯标准库，任何 python 都能跑。
    const globalConfig = getGlobalConfig();
    const venvPath = toNativePath(globalConfig.venv_path || path.join(ROOT_DIR, 'venv'));
    const venvPython = isWindows
        ? path.join(venvPath, 'Scripts', 'python.exe')
        : path.join(venvPath, 'bin', 'python');
    if (fs.existsSync(venvPython)) return venvPython;
    return isWindows ? 'python' : 'python3';
}

// llama 工具文件探测：与 tools/caption_images.py 的 find_server_exe/find_model 同逻辑
function findCaptionLlamaServer() {
    const exact = path.join(CAPTION_LLAMA_DIR, 'llama-server.exe');
    if (fs.existsSync(exact)) return exact;
    try {
        const sub = fs.readdirSync(CAPTION_LLAMA_DIR, { withFileTypes: true });
        for (const e of sub) {
            if (e.isDirectory()) {
                const inner = path.join(CAPTION_LLAMA_DIR, e.name, 'llama-server.exe');
                if (fs.existsSync(inner)) return inner;
            }
        }
    } catch (_) { }
    return null;
}

function findCaptionLlamaModel() {
    const exact = path.join(CAPTION_LLAMA_DIR, CAPTION_MODEL_NAME);
    return fs.existsSync(exact) ? exact : null;
}

function findCaptionLlamaMmproj() {
    const exact = path.join(CAPTION_LLAMA_DIR, CAPTION_MMPROJ_NAME);
    return fs.existsSync(exact) ? exact : null;
}

// 目录扫描：给前端「浏览」用的子目录清单（含图片计数），也用于开始前校验
function scanCaptionImageDir(dirPath) {
    const target = resolveCaptionPath(dirPath) ||
        path.join(ROOT_DIR, 'datasets');
    let exists = false;
    let entries = [];
    if (target && fs.existsSync(target) && fs.statSync(target).isDirectory()) {
        exists = true;
        try {
            entries = fs.readdirSync(target, { withFileTypes: true })
                .filter(e => e.isDirectory())
                .map(e => {
                    const full = path.join(target, e.name);
                    let imageCount = 0;
                    try {
                        imageCount = fs.readdirSync(full)
                            .filter(f => CAPTION_IMAGE_EXTS.has(path.extname(f).toLowerCase())).length;
                    } catch (_) { }
                    return { name: e.name, path: full, imageCount };
                })
                .sort((a, b) => a.name.localeCompare(b.name, 'zh-Hans-CN'));
        } catch (_) { }
    }
    return { dir: target, exists, entries };
}

// 相对路径解析：先按 server cwd，再按项目根（与脚本 resolve_path 的「当前目录 → 项目根」
// 双解析保持一致；脚本由 server 以 cwd=ROOT_DIR 拉起，行为对齐）
function resolveCaptionPath(dirPath) {
    const clean = toNativePath(String(dirPath || '')).trim();
    if (!clean) return '';
    if (path.isAbsolute(clean)) return clean;
    const rootBased = path.join(ROOT_DIR, clean);
    if (fs.existsSync(rootBased)) return rootBased;
    return clean;
}

function countCaptionImages(dirPath) {
    try {
        return fs.readdirSync(resolveCaptionPath(dirPath))
            .filter(f => CAPTION_IMAGE_EXTS.has(path.extname(f).toLowerCase())).length;
    } catch (_) {
        return 0;
    }
}

function captionAppendLog(data) {
    const text = data.toString();
    if (captionManager.logStream) {
        try { captionManager.logStream.write(text); } catch (_) { }
    }
    // 按 \r / \n 切行（脚本逐行 flush，不依赖分块边界）
    captionManager.rawTail += text;
    const parts = captionManager.rawTail.split(/\r\n|\n|\r/);
    captionManager.rawTail = parts.pop() || '';
    for (const line of parts) {
        captionManager.logBuffer.push(line);
        captionManager.totalLines++;
        // 进度行：[N/M] 完成/失败 …（已处理 N 张）与 [N/M] img ...（正在处理第 N 张）
        const pm = line.match(/^\[(\d+)\/(\d+)\]/);
        if (pm) {
            const idx = parseInt(pm[1], 10);
            captionManager.progress.total = parseInt(pm[2], 10);
            // 「完成/失败」= 第 N 张已落盘 → done=N；开始行 = 第 N 张处理中 → done=N-1
            captionManager.progress.done = /^\[(\d+)\/(\d+)\]\s*(完成|失败)/.test(line)
                ? idx : Math.max(0, idx - 1);
        }
        // 计划行：[plan] 共 X 张图：待生成 Y 张，跳过 Z 张
        const plan = line.match(/^\[plan\].*待生成\s*(\d+)\s*张/);
        if (plan && captionManager.progress.total == null) {
            captionManager.progress.total = parseInt(plan[1], 10);
        }
        // 统计汇总行：[stats] 成功 X / 失败 Y / 总耗时 ...
        if (/^\[stats\]\s*成功/.test(line)) {
            captionManager.stats = line;
        }
    }
    if (captionManager.logBuffer.length > CAPTION_LOG_MAX) {
        captionManager.logBuffer.splice(0, captionManager.logBuffer.length - CAPTION_LOG_MAX);
    }
    broadcastLog(CAPTION_JOB, text);
}

function captionResetLogState() {
    captionManager.logBuffer = [];
    captionManager.rawTail = '';
    captionManager.totalLines = 0;
    captionManager.progress = { done: 0, total: null };
    captionManager.stats = null;
    captionManager.exitCode = null;
    captionManager.stoppedByUser = false;
}

function captionFinish(code) {
    captionManager.exitCode = code;
    captionManager.state = 'idle';
    captionManager.pid = null;
    captionManager.proc = null;
    if (captionManager.logStream) {
        try { captionManager.logStream.end(); } catch (_) { }
        captionManager.logStream = null;
    }
    const label = captionManager.stoppedByUser ? '已停止' : (code === 0 ? '完成' : '结束');
    captionAppendLog(`\n--- 打标${label}（退出码：${code}）---\n`);
    broadcastStatus(CAPTION_JOB, 'idle');
}

// POST /api/caption/start  body: { image_dir, trigger?, style?, overwrite?, out?, max_tokens? }
app.post('/api/caption/start', (req, res) => {
    try {
        if (captionManager.state === 'running') {
            return res.status(400).json({ error: '打标已在运行中，请先停止当前打标再开始新任务' });
        }
        if (captionManager.state === 'stopping') {
            return res.status(400).json({ error: '打标正在停止，请稍候几秒再开始' });
        }
        // GPU 互斥：训练运行中拒绝开始打标（复用 runningJobs 的训练状态判断）
        const trainingJob = [...runningJobs.entries()].find(([, j]) => j.type === 'training');
        if (trainingJob) {
            return res.status(400).json({
                error: `训练正在运行中（任务「${trainingJob[0]}」），无法开始打标：二者共用 GPU，请等训练结束或先停止训练`
            });
        }

        const body = req.body || {};
        const imageDir = stripQuotes(String(body.image_dir || '')).trim();
        const outDir = stripQuotes(String(body.out || '')).trim();
        const trigger = stripQuotes(String(body.trigger || '')).trim();
        const style = body.style === 'sdxl' ? 'sdxl' : 'anima';
        const overwrite = !!body.overwrite;
        let maxTokens = parseInt(body.max_tokens, 10);
        if (!Number.isFinite(maxTokens) || maxTokens <= 0) maxTokens = 150;
        // WD14 标签阈值（仅 sdxl 风格使用），0.05-0.95，默认 0.35
        let threshold = parseFloat(body.threshold);
        if (!Number.isFinite(threshold) || threshold < 0.05 || threshold > 0.95) threshold = 0.35;

        if (!imageDir) {
            return res.status(400).json({ error: '请先填写图片目录' });
        }
        const nativeImageDir = resolveCaptionPath(imageDir);
        if (!fs.existsSync(nativeImageDir) || !fs.statSync(nativeImageDir).isDirectory()) {
            return res.status(400).json({ error: `图片目录不存在：${imageDir}` });
        }
        const imageCount = countCaptionImages(imageDir);
        if (imageCount === 0) {
            return res.status(400).json({
                error: `目录里没有图片（支持 png/jpg/jpeg/webp/bmp）：${imageDir}`
            });
        }
        // 引擎分工：anima=本地 Qwen 多模态（llama.cpp Vulkan）；sdxl=包内 WD14 ONNX（CPU）
        let capArgs = [];
        let engineLabel = '';
        let modelLabel = '';
        if (style === 'sdxl') {
            if (!fs.existsSync(CAPTION_WD14_SCRIPT)) {
                return res.status(400).json({ error: `打标脚本不存在：${CAPTION_WD14_SCRIPT}` });
            }
            if (!fs.existsSync(CAPTION_WD14_MODEL) || !fs.existsSync(CAPTION_WD14_TAGS)) {
                return res.status(400).json({
                    error: `找不到 WD14 模型文件：需 ${CAPTION_WD14_MODEL} 与 selected_tags.csv`
                });
            }
            // python tools/wd14_caption.py --image-dir ... [--out-dir] [--trigger] --model-dir ...
            capArgs = [CAPTION_WD14_SCRIPT, '--image-dir', imageDir];
            if (outDir) capArgs.push('--out-dir', outDir);
            if (trigger) capArgs.push('--trigger', trigger);
            capArgs.push('--threshold', String(threshold));
            capArgs.push('--model-dir', CAPTION_WD14_DIR);
            if (overwrite) capArgs.push('--overwrite');
            engineLabel = 'WD14 wd-swinv2-v3（onnxruntime CPU）';
            modelLabel = 'models/tagger/wd-swinv2-v3/model.onnx';
        } else {
            const serverExe = findCaptionLlamaServer();
            if (!serverExe) {
                return res.status(400).json({
                    error: `找不到 llama-server.exe（默认找 ${CAPTION_LLAMA_DIR}\\llama-server.exe），请先按 tools/README-打标.md 放置 llama.cpp Vulkan 包`
                });
            }
            const modelGguf = findCaptionLlamaModel();
            if (!modelGguf) {
                return res.status(400).json({
                    error: `找不到主模型 gguf（默认找 ${CAPTION_LLAMA_DIR}\\${CAPTION_MODEL_NAME}），请先按 tools/README-打标.md 下载`
                });
            }
            const mmprojGguf = findCaptionLlamaMmproj();
            if (!mmprojGguf) {
                return res.status(400).json({
                    error: `找不到视觉投影器 mmproj（默认找 ${CAPTION_LLAMA_DIR}\\${CAPTION_MMPROJ_NAME}），请先按 tools/README-打标.md 下载`
                });
            }
            if (!fs.existsSync(CAPTION_SCRIPT_PATH)) {
                return res.status(400).json({ error: `打标脚本不存在：${CAPTION_SCRIPT_PATH}` });
            }

            // 组装命令行：python tools/caption_images.py --image_dir ... [--out] [--trigger] [--style] [--overwrite] [--max-tokens]
            capArgs = [CAPTION_SCRIPT_PATH, '--image_dir', imageDir];
            if (outDir) capArgs.push('--out', outDir);
            if (trigger) capArgs.push('--trigger', trigger);
            capArgs.push('--style', style);
            if (overwrite) capArgs.push('--overwrite');
            capArgs.push('--max-tokens', String(maxTokens));
            // 显式传模型与 mmproj，避免脚本 fallback 到旧模型/旧投影器
            capArgs.push('--model', modelGguf, '--mmproj', mmprojGguf);
            engineLabel = 'Qwen3.5-4B（llama.cpp Vulkan）';
            modelLabel = path.basename(modelGguf);
        }

        fs.mkdirSync(CAPTION_TMP_DIR, { recursive: true });
        const logPath = path.join(CAPTION_TMP_DIR, `caption_ui_${DEFAULT_PORT}.log`);
        captionResetLogState();
        captionManager.logStream = fs.createWriteStream(logPath, { flags: 'a' });
        captionManager.logStream.on('error', (err) =>
            console.error(`[Caption/LogFile] ${err.message}`));

        // 纯标准库脚本：任何 python 可跑；PYTHONUTF8=1 必带（不加 -I/-E，会吞掉该变量）
        const proc = spawn(getCaptionPythonCmd(), capArgs, {
            cwd: ROOT_DIR,
            env: { ...process.env, PYTHONUTF8: '1' },
            windowsHide: true,
        });

        captionManager.proc = proc;
        captionManager.pid = proc.pid;
        captionManager.startedAt = Date.now();
        captionManager.args = { image_dir: imageDir, out: outDir, trigger, style, overwrite, max_tokens: maxTokens, threshold, engine: engineLabel, model: modelLabel };
        captionManager.state = 'running';

        captionAppendLog(`[ui] 开始打标：${imageDir}${outDir ? ` → ${outDir}` : ''}（风格 ${style} · ${engineLabel}${style === 'sdxl' ? `，阈值 ${threshold}` : ''}${trigger ? `，触发词「${trigger}」` : ''}${overwrite ? '，覆盖重打' : ''}）\n`);

        proc.stdout.on('data', captionAppendLog);
        proc.stderr.on('data', captionAppendLog);
        proc.stdout.on('error', (err) => console.error(`[Caption/stdout] ${err.message}`));
        proc.stderr.on('error', (err) => console.error(`[Caption/stderr] ${err.message}`));

        proc.on('close', (code) => {
            if (captionManager.proc === proc) captionFinish(code);
        });
        proc.on('error', (err) => {
            captionAppendLog(`\n错误：${err.message}\n`);
            if (captionManager.proc === proc) captionFinish(1);
        });

        broadcastStatus(CAPTION_JOB, 'running');
        console.log(`[Caption] started pid=${proc.pid} dir=${imageDir} style=${style} log=${logPath}`);
        res.json({ success: true, pid: proc.pid, logFile: logPath, imageCount });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// GET /api/caption/status → 运行状态 + 进度 N/M + 最近 20 行 + 统计行（轮询兜底，500ms）
app.get('/api/caption/status', (req, res) => {
    try {
        const tailN = Math.min(parseInt(req.query.tail, 10) || 20, CAPTION_LOG_MAX);
        res.json({
            running: captionManager.state === 'running',
            state: captionManager.state,
            progress: captionManager.progress,
            stats: captionManager.stats,
            exitCode: captionManager.exitCode,
            totalLines: captionManager.totalLines,
            lines: captionManager.logBuffer.slice(-tailN),
            pid: captionManager.pid,
            startedAt: captionManager.startedAt,
            args: captionManager.args,
            logFile: path.join(CAPTION_TMP_DIR, `caption_ui_${DEFAULT_PORT}.log`),
            anyTrainingRunning: [...runningJobs.values()].some(j => j.type === 'training'),
        });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// POST /api/caption/stop → 按 PID 杀打标脚本进程树（taskkill /T 连带 llama-server 子进程）
app.post('/api/caption/stop', async (req, res) => {
    try {
        if (captionManager.state !== 'running' || !captionManager.pid) {
            return res.status(400).json({ error: '打标未在运行' });
        }
        captionManager.state = 'stopping';
        captionManager.stoppedByUser = true;
        broadcastStatus(CAPTION_JOB, 'stopping');
        await killProcess(captionManager.pid, 8000);
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// GET /api/caption/dirs?path=... → 目录扫描（前端「浏览」选图片目录用；默认扫 datasets/）
app.get('/api/caption/dirs', (req, res) => {
    try {
        const scan = scanCaptionImageDir(req.query.path);
        let parent = null;
        const p = scan.dir && path.dirname(scan.dir);
        if (p && p !== scan.dir && path.resolve(p) !== path.resolve(CAPTION_LLAMA_DIR)) parent = p;
        res.json({ dir: scan.dir, parent, exists: scan.exists, entries: scan.entries });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});
// XPU-webui END

// Find the most recently modified state folder in a job's output directory
function findLastStateDir(jobPath) {
    const outputDir = path.join(jobPath, 'output');
    if (!fs.existsSync(outputDir)) return null;
    try {
        const entries = fs.readdirSync(outputDir)
            .filter(f => f.endsWith('-state'))
            .map(f => {
                const full = path.join(outputDir, f);
                try {
                    const st = fs.statSync(full);
                    return st.isDirectory() ? { path: full, mtime: st.mtimeMs } : null;
                } catch { return null; }
            })
            .filter(Boolean)
            .sort((a, b) => b.mtime - a.mtime);
        return entries.length > 0 ? entries[0].path : null;
    } catch (err) {
        return null;
    }
}

// Build the full TOML config file for training, merging global model paths + job paths
// XPU-webui BEGIN: t-21 扩展需求① —— 可选传入预先解析的 jobConfig（train/start 已读过）；
// 任务 config.toml 带 model_arguments（任务头部三路径字段保存的结果）时，Anima 模型路径
// 以任务级为准，不再隐式依赖全局配置；旧任务无 model_arguments → 行为与接线前逐字一致。
function buildTrainingConfig(jobName, jobPath, preParsedJobConfig) {
    const globalConfig = getGlobalConfig();
    const configPath = path.join(jobPath, 'config.toml');
    const jobConfig = preParsedJobConfig || TOML.parse(fs.readFileSync(configPath, 'utf8'));

    const outputDir = path.join(jobPath, 'output');
    const loggingDir = path.join(jobPath, 'logs');
    const datasetConfigPath = path.join(jobPath, 'dataset.toml');
    const samplePromptsPath = path.join(jobPath, 'sample_prompts.txt');

    // Build the merged config
    const merged = {};

    // Resolve architecture from job config
    const arch = getArchForJob(jobConfig);

    // Model arguments from global config, mapped through registry
    merged.model_arguments = buildModelArgs(arch, globalConfig);
    // XPU-webui BEGIN: 任务级路径覆盖（t-21 扩展需求①）——
    // 仅当任务 config 带 model_arguments（新 UI 保存的 Anima 任务）时生效；
    // 每键取任务值，缺键/空值回退全局（防手改 config.toml 少字段导致空路径）。
    // Anima 分支其余逻辑零改动，旧任务（无 model_arguments）逐字不变。
    if (jobConfig.model_arguments && typeof jobConfig.model_arguments === 'object') {
        const jobMa = jobConfig.model_arguments;
        for (const key of Object.keys(merged.model_arguments)) {
            const v = stripQuotes(String(jobMa[key] ?? '')).trim();
            if (v) merged.model_arguments[key] = v;
        }
    }
    // XPU-webui END

    // Dataset arguments
    merged.dataset_arguments = {
        dataset_config: datasetConfigPath,
        cache_latents_to_disk: jobConfig.training_arguments?.cache_latents_to_disk ?? true,
        cache_text_encoder_outputs_to_disk: jobConfig.training_arguments?.cache_text_encoder_outputs_to_disk ?? true
    };

    // Training arguments (remove cache args since they're in dataset_arguments)
    const trainingArgs = { ...jobConfig.training_arguments };
    delete trainingArgs.cache_latents_to_disk;
    delete trainingArgs.cache_text_encoder_outputs_to_disk;
    merged.training_arguments = {
        ...trainingArgs,
        output_dir: outputDir,
        logging_dir: loggingDir,
        save_state: true,
        save_last_n_steps_state: 1,
        save_last_n_epochs_state: 1
    };

    // Move resume from network_args to training_args
    if (jobConfig.network_arguments?.resume) {
        merged.training_arguments.resume = jobConfig.network_arguments.resume;
    }

    // Auto-resume: detect last state if checkbox enabled and no explicit resume set
    if (jobConfig.network_arguments?.auto_resume_last_state && !merged.training_arguments.resume) {
        const lastState = findLastStateDir(jobPath);
        if (lastState) {
            merged.training_arguments.resume = lastState;
            console.log(`[auto-resume] Detected last state: ${lastState}`);
        } else {
            console.log(`[auto-resume] No saved state found in ${outputDir}, starting fresh.`);
        }
    }

    // Add sample prompts if file exists and has content
    if (fs.existsSync(samplePromptsPath)) {
        const prompts = fs.readFileSync(samplePromptsPath, 'utf8').trim();
        if (prompts.length > 0) {
            const ta = jobConfig.training_arguments || {};
            if (ta.sample_every_n_steps || ta.sample_every_n_epochs) {
                merged.sample_arguments = {
                    sample_prompts: samplePromptsPath
                };

                //prefer steps if set, otherwise epochs
                if (ta.sample_every_n_steps) {
                    merged.sample_arguments.sample_every_n_steps = ta.sample_every_n_steps;
                } else {
                    merged.sample_arguments.sample_every_n_epochs = ta.sample_every_n_epochs || 1;
                }
            }
        }
    }

    delete merged.training_arguments.sample_every_n_epochs;
    delete merged.training_arguments.sample_every_n_steps;

    // Convert freeze_llm_adapter flag → llm_adapter_lr: 0 (works for both DDP and TP+SP FFT)
    if (merged.training_arguments.freeze_llm_adapter) {
        merged.training_arguments.llm_adapter_lr = 0;
    }
    delete merged.training_arguments.freeze_llm_adapter;

    // Network arguments
    merged.network_arguments = { ...jobConfig.network_arguments };
    delete merged.network_arguments.resume;
    delete merged.network_arguments.auto_resume_last_state;

    // Anima arguments
    if (jobConfig.anima_arguments) {
        merged.anima_arguments = { ...jobConfig.anima_arguments };
    }

    // Lumina arguments
    if (jobConfig.lumina_arguments) {
        merged.lumina_arguments = { ...jobConfig.lumina_arguments };
    }

    return merged;
}

// XPU-webui BEGIN: SDXL merged config builder (t-21).
// 字段集对齐 benchmarks/sdxl_smoke.toml（t-18 已在 XPU 冒烟验证）。
// Anima 走 buildTrainingConfig，本函数只服务 model_type=sdxl 的任务，互不影响。
// XPU-webui BEGIN: TE 输出缓存与数据集标注增强的互斥谓词（t-21 实跑修正），
// 与 library/train_util.py is_text_encoder_output_cacheable 逐项对齐；解析失败时不拦截，
// 交由训练脚本自身报错（fail-loud 语义与 Anima 分支一致）。
function sdxlTeOutputCacheCompatible(jobPath) {
    try {
        const dsPath = path.join(jobPath, 'dataset.toml');
        if (!fs.existsSync(dsPath)) return true;
        const ds = TOML.parse(fs.readFileSync(dsPath, 'utf8'));
        const subsets = [];
        for (const d of (ds.datasets || [])) {
            subsets.push(...(d.subsets && d.subsets.length > 0 ? d.subsets : [{}]));
        }
        if (subsets.length === 0) return true;
        return subsets.every(s =>
            !(Number(s.caption_dropout_rate || 0) > 0
                || s.shuffle_caption === true
                || Number(s.token_warmup_step || 0) > 0
                || Number(s.caption_tag_dropout_rate || 0) > 0));
    } catch (e) {
        console.warn('SDXL TE-cache compatibility check skipped:', e.message);
        return true;
    }
}
// XPU-webui END
function buildSdxlTrainingConfig(jobName, jobPath, jobConfig) {
    const outputDir = path.join(jobPath, 'output');
    const datasetConfigPath = path.join(jobPath, 'dataset.toml');
    const ta = jobConfig.training_arguments || {};
    const na = jobConfig.network_arguments || {};
    const ma = jobConfig.model_arguments || {};

    const merged = {};

    // [model_arguments]：底模来自任务头部「底模」选择；vae 留空 = 用底模内嵌 VAE（不写字段）
    const modelArgs = {
        pretrained_model_name_or_path: stripQuotes(ma.pretrained_model_name_or_path || '')
    };
    const vae = stripQuotes(ma.vae || '');
    if (vae) modelArgs.vae = vae;
    merged.model_arguments = modelArgs;
    // XPU-webui BEGIN: 可选文本编码器（t-21 扩展需求②）——
    // sdxl_train_network.py 的 load_target_model 只接受 pretrained_model_name_or_path
    // 与 vae 两个路径参数（TE 一律从底模内嵌读取，无 text_encoder1/2 参数）；写进 toml
    // 会被 argparse 静默忽略，造成「看似生效」的假象，故该字段只在任务配置与记忆中
    // 持久化、不进 toml，并在填写时打告警日志说明真实行为。
    const sdxlTe = stripQuotes(String(ma.text_encoder1 || ''));
    if (sdxlTe) {
        console.warn(`[t-21] SDXL 文本编码器字段仅做记忆（脚本不支持替换，训练使用底模内嵌 TE）：${sdxlTe}`);
    }
    // XPU-webui END

    // [dataset_arguments]
    const networkTrainUnetOnly = na.network_train_unet_only ?? true;
    // assert 约束：cache_text_encoder_outputs 需要 network_train_unet_only，否则强制关闭
    // XPU-webui BEGIN: t-21 实跑修正 —— sdxl_train_network assert_extra_args 对
    // cache_text_encoder_outputs 硬断言数据集不可用 caption_dropout_rate /
    // shuffle_caption / token_warmup_step / caption_tag_dropout_rate
    // （sdxl_train_network.py:33-39，谓词同 train_util.is_text_encoder_output_cacheable）。
    // UI 模板默认勾选 TE 缓存 + 数据集模板默认 caption_dropout_rate=0.05 的组合会直接
    // exit 1，因此在生成 merged config 前按同一谓词读 dataset.toml 门控，冲突时自动关缓存。
    const cacheTe = (ta.cache_text_encoder_outputs_to_disk ?? false) && networkTrainUnetOnly
        && sdxlTeOutputCacheCompatible(jobPath);
    // XPU-webui END
    merged.dataset_arguments = {
        dataset_config: datasetConfigPath,
        cache_latents: false,
        cache_latents_to_disk: ta.cache_latents_to_disk ?? true,
        cache_text_encoder_outputs: cacheTe
    };
    if (cacheTe) merged.dataset_arguments.cache_text_encoder_outputs_to_disk = true;

    // [training_arguments]：白名单字段（sdxl_train_network.py / train_util 可解析）
    // XPU: FlashAttention 风格 = library/xpu_flash_attention.py 分块实现；
    // CUDA: flash-attn（若安装，否则 SDPA）。四种注意力后端互斥。
    // SDXL 的 flash_attn 由 sdxl_train_network.py --flash_attn 接收。
    const useFlashAttn = ta.flash_attn !== false;
    const train = {
        output_dir: outputDir,
        output_name: ta.output_name || 'my_sdxl_lora',
        save_model_as: ta.save_model_as || 'safetensors',
        save_precision: ta.save_precision || 'bf16',
        mixed_precision: ta.mixed_precision || 'bf16',
        gradient_checkpointing: ta.gradient_checkpointing ?? true,
        sdpa: !useFlashAttn,
        xformers: false,
        mem_eff_attn: false,
        ...(useFlashAttn ? { flash_attn: true } : {}),
        optimizer_type: ta.optimizer_type || 'AdamW8bit',
        learning_rate: ta.learning_rate ?? 1e-4,
        lr_scheduler: ta.lr_scheduler || 'constant',
        lr_warmup_steps: ta.lr_warmup_steps ?? 0,
        max_grad_norm: ta.max_grad_norm ?? 1.0,
        max_data_loader_n_workers: ta.max_data_loader_n_workers ?? 0,
        persistent_data_loader_workers: ta.persistent_data_loader_workers ?? false
    };
    // XPU-webui: SDXL 的 CLIP tokenizer 默认从 HuggingFace Hub 拉取，huggingface.co 不可达时训练直接崩；
    // 包内预先缓存好两个 tokenizer（openai/clip-vit-large-patch14、laion/CLIP-ViT-bigG-14-...），
    // 存在时指定 tokenizer_cache_dir 走本地，缺失则保持默认行为。
    {
        const tokenizerCache = path.join(ROOT_DIR, 'tokenizer_cache');
        const hasBoth = fs.existsSync(path.join(tokenizerCache, 'openai_clip-vit-large-patch14'))
            && fs.existsSync(path.join(tokenizerCache, 'laion_CLIP-ViT-bigG-14-laion2B-39B-b160k'));
        if (hasBoth) train.tokenizer_cache_dir = tokenizerCache;
    }
    if (Array.isArray(ta.optimizer_args) && ta.optimizer_args.length > 0) {
        train.optimizer_args = ta.optimizer_args;
    }
    if (ta.max_train_steps && ta.max_train_steps > 0) {
        train.max_train_steps = ta.max_train_steps;
    } else {
        train.max_train_epochs = ta.max_train_epochs ?? 20;
    }
    // XPU-webui BEGIN: 存盘间隔与训练长度解耦（t-24 修）——
    // save_every_n_steps 原先只写在 max_train_steps 分支内，导致「按轮训练 + 按步存盘」
    // 的任务（空调/冷澈：max_train_epochs=40/50 + save_every_n_steps=200）在 merged config
    // 里整键丢失，全程只在训练结束时存 final 一档，中途 200/400/600/800 步档从未生成。
    // kohya 本身允许二者并存（按步与按轮各自触发），故统一在主流程写出。
    if (Number(ta.save_every_n_steps) > 0) train.save_every_n_steps = Math.round(Number(ta.save_every_n_steps));
    if (Number(ta.save_every_n_epochs) > 0) train.save_every_n_epochs = Math.round(Number(ta.save_every_n_epochs));
    // XPU-webui END
    // XPU-webui BEGIN: 训练状态（优化器/调度器/RNG）保存 —— 强制开启，不再看任务里的 save_state。
    // 每次存权重（按步/按轮）同步存 state，只保留最近 1 份，避免每份几百 MB 堆积。
    // 2026-12-02：banai 因 config 里 save_state=false 丢了 1100 步进度，改成默认强制。
    train.save_state = true;
    train.save_state_on_train_end = true;
    train.save_last_n_epochs_state = Number(ta.save_last_n_epochs_state) > 0 ? Math.round(Number(ta.save_last_n_epochs_state)) : 1;
    train.save_last_n_steps_state = Number(ta.save_last_n_steps_state) > 0 ? Math.round(Number(ta.save_last_n_steps_state)) : 1;
    // XPU-webui END
    if (ta.gradient_accumulation_steps && ta.gradient_accumulation_steps > 1) {
        train.gradient_accumulation_steps = ta.gradient_accumulation_steps;
    }
    if (ta.seed !== undefined && ta.seed !== null && ta.seed !== '') train.seed = ta.seed;
    // XPU-webui BEGIN: CLIP 层数（clip_skip，t-23）——
    // N = 两个文本编码器都取倒数第 N 层（与 kohya / A1111 的 clip_skip 同义）；
    // 2 = SDXL 标准（CLIP-L / CLIP-G 均取 penultimate），1 = 最后一层；训练与 TE 缓存都用该层。
    if (ta.clip_skip !== undefined && ta.clip_skip !== null && ta.clip_skip !== '') {
        const clipSkip = Number(ta.clip_skip);
        if (Number.isFinite(clipSkip) && clipSkip >= 1 && clipSkip <= 12) {
            train.clip_skip = Math.round(clipSkip);
        } else {
            console.warn(`[t-23] 忽略非法 clip_skip（应为 1-12）：${ta.clip_skip}`);
        }
    }
    // XPU-webui END
    // XPU-webui BEGIN: t-21 实跑修正 —— train_util.prepare_accelerator 对
    // log_with=tensorboard 硬性要求 logging_dir（ValueError: logging_dir is required
    // when log_with is tensorboard），任务 logs 目录由训练启动流程保证存在
    if (ta.log_with) {
        train.log_with = ta.log_with;
        train.logging_dir = path.join(jobPath, 'logs');
    }
    // XPU-webui END
    if (ta.lowram) train.lowram = true;
    if (ta.blocks_to_swap && ta.blocks_to_swap > 0) train.blocks_to_swap = ta.blocks_to_swap;
    if (ta.step_profile) train.step_profile = true;
    if (ta.profile_microbatch) train.profile_microbatch = true;
    // 2026-12-18 汐安：按桶分组顺序（同分辨率批次连续跑完再换下一个桶，桶按分辨率从大到小、每轮循环）——
    // 减少每步切换 shape 导致的 oneDNN primitive 重建与 XPU 分配器按形状缓存膨胀。默认开启，显式 false 才关。
    if (ta.bucket_grouped_batches !== false) train.bucket_grouped_batches = true;
    if (ta.disable_bucket_shuffle) train.disable_bucket_shuffle = true;
    // XPU-webui BEGIN: SDXL 续训支持（ta.resume / na.auto_resume_last_state）——
    // Anima 分支早就有，SDXL 白名单此前漏接，导致 --resume 写不进 merged config
    {
        const explicitResume = stripQuotes(String(ta.resume || na.resume || ''));
        if (explicitResume) {
            if (fs.existsSync(toNativePath(explicitResume))) {
                train.resume = explicitResume;
            } else {
                console.warn(`[resume] state 目录不存在，忽略：${explicitResume}`);
            }
        } else if (na.auto_resume_last_state !== false) {
            const lastState = findLastStateDir(jobPath);
            if (lastState) {
                train.resume = lastState;
                console.log(`[auto-resume] Detected last state: ${lastState}`);
            } else {
                console.log(`[auto-resume] No saved state found in ${outputDir}, starting fresh.`);
            }
        }
    }
    // XPU-webui END
    merged.training_arguments = train;

    // [network_arguments]：network_module 固定 networks.lora（SDXL 标准 LoRA）
    merged.network_arguments = {
        network_module: 'networks.lora',
        network_dim: na.network_dim ?? 8,
        network_alpha: na.network_alpha ?? 8,
        network_train_unet_only: networkTrainUnetOnly
    };
    if (na.network_weights) merged.network_arguments.network_weights = stripQuotes(na.network_weights);
    if (Array.isArray(na.network_args) && na.network_args.length > 0) {
        merged.network_arguments.network_args = na.network_args;
    }
    if (typeof na.network_dropout === 'number' && na.network_dropout > 0) {
        merged.network_arguments.network_dropout = na.network_dropout;
    }

    return merged;
}
// XPU-webui END

// --- WebSocket ---

// Heartbeat: terminate dead connections so wss.clients never accumulates stale entries
setInterval(() => {
    wss.clients.forEach(ws => {
        if (ws.isAlive === false) { ws.terminate(); return; }
        ws.isAlive = false;
        ws.ping();
    });
}, 30000);

wss.on('connection', (ws) => {
    ws.isAlive = true;
    ws.on('pong', () => { ws.isAlive = true; });
    ws.subscribedJob = null;

    ws.on('message', (message) => {
        try {
            const msg = JSON.parse(message);
            // XPU-webui BEGIN: 打标日志频道订阅（t-22）——独立消息类型，不影响既有单任务订阅；
            // 订阅即回真实状态 + 全量日志缓冲，重连后自愈。
            if (msg.type === 'subscribe-caption') {
                if (!wsClients.has(CAPTION_JOB)) wsClients.set(CAPTION_JOB, new Set());
                wsClients.get(CAPTION_JOB).add(ws);
                ws.captionSubscribed = true;
                ws.send(JSON.stringify({
                    job: CAPTION_JOB,
                    type: 'status',
                    data: captionManager.state === 'running' ? 'running' : 'idle'
                }));
                if (captionManager.logBuffer.length > 0) {
                    ws.send(JSON.stringify({
                        job: CAPTION_JOB,
                        type: 'log',
                        data: captionManager.logBuffer.join('\n') + '\n'
                    }));
                }
                return;
            }
            // XPU-webui END
            if (msg.type === 'subscribe' && msg.job) {
                // Unsubscribe from previous
                if (ws.subscribedJob) {
                    const oldClients = wsClients.get(ws.subscribedJob);
                    if (oldClients) oldClients.delete(ws);
                }
                // Subscribe to new
                ws.subscribedJob = msg.job;
                if (!wsClients.has(msg.job)) {
                    wsClients.set(msg.job, new Set());
                }
                wsClients.get(msg.job).add(ws);

                // Send current status
                const isRunning = runningJobs.has(msg.job);
                ws.send(JSON.stringify({
                    job: msg.job,
                    type: 'status',
                    data: isRunning ? 'running' : 'idle'
                }));

                // Send buffered logs
                const jobData = runningJobs.get(msg.job);
                if (jobData && jobData.logBuffer) {
                    ws.send(JSON.stringify({
                        job: msg.job,
                        type: 'log',
                        data: jobData.logBuffer.join('')
                    }));
                }
            }
        } catch (e) {
            // ignore
        }
    });

    ws.on('close', () => {
        if (ws.subscribedJob) {
            const clients = wsClients.get(ws.subscribedJob);
            if (clients) clients.delete(ws);
        }
        // XPU-webui BEGIN: 打标频道退订（t-22）
        if (ws.captionSubscribed) {
            const capClients = wsClients.get(CAPTION_JOB);
            if (capClients) capClients.delete(ws);
        }
        // XPU-webui END
    });
});

// --- Global Config API ---

app.get('/api/global-config', (req, res) => {
    try {
        res.json(getGlobalConfig());
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.put('/api/global-config', (req, res) => {
    try {
        const body = req.body;
        if (body.model_paths) {
            for (const key in body.model_paths) {
                body.model_paths[key] = stripQuotes(body.model_paths[key]);
            }
        }
        // XPU-webui BEGIN: keep [base_model_dirs] when client payload omits it (t-21)
        if (!body.base_model_dirs) {
            try {
                if (fs.existsSync(GLOBAL_CONFIG_PATH)) {
                    const existing = TOML.parse(fs.readFileSync(GLOBAL_CONFIG_PATH, 'utf8'));
                    if (existing.base_model_dirs) body.base_model_dirs = existing.base_model_dirs;
                }
            } catch (e) {
                console.warn('Failed to preserve base_model_dirs:', e.message);
            }
        }
        // XPU-webui END
        const tomlStr = TOML.stringify(body);
        fs.writeFileSync(GLOBAL_CONFIG_PATH, tomlStr, 'utf8');
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Background Image API ---

app.post('/api/global/background', (req, res) => {
    try {
        const { image } = req.body;
        if (!image) return res.status(400).json({ error: '没有图片数据' });

        const base64Data = image.replace(/^data:image\/\w+;base64,/, '');
        const extension = image.split(';')[0].split('/')[1];
        const filename = `bg_${Date.now()}.${extension}`;
        const filePath = path.join(UPLOAD_DIR, filename);

        // Delete old backgrounds
        if (fs.existsSync(UPLOAD_DIR)) {
            fs.readdirSync(UPLOAD_DIR).forEach(file => fs.unlinkSync(path.join(UPLOAD_DIR, file)));
        }

        fs.writeFileSync(filePath, base64Data, 'base64');
        res.json({ success: true, url: `/uploads/${filename}` });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.delete('/api/global/background', (req, res) => {
    try {
        if (fs.existsSync(UPLOAD_DIR)) {
            fs.readdirSync(UPLOAD_DIR).forEach(file => fs.unlinkSync(path.join(UPLOAD_DIR, file)));
        }
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- System API Routes ---

app.get('/api/system/gpus', async (req, res) => {
    const gpus = await getDetectedGPUs();
    res.json(gpus);
});

// --- Job API Routes ---

// List all jobs
app.get('/api/jobs', (req, res) => {
    try {
        if (!fs.existsSync(JOBS_DIR)) return res.json([]);
        const jobs = fs.readdirSync(JOBS_DIR, { withFileTypes: true })
            .filter(d => d.isDirectory())
            .map(d => {
                const configPath = path.join(JOBS_DIR, d.name, 'config.toml');
                const hasConfig = fs.existsSync(configPath);
                let mtime = 0;
                if (hasConfig) {
                    try { mtime = fs.statSync(configPath).mtimeMs; } catch (e) { }
                }
                return {
                    name: d.name,
                    hasConfig,
                    running: runningJobs.has(d.name),
                    mtime
                };
            })
            .sort((a, b) => b.mtime - a.mtime);
        res.json(jobs);
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Create new job
app.post('/api/jobs', (req, res) => {
    try {
        const { name } = req.body;
        if (!name) return res.status(400).json({ error: '请输入任务名称' });

        const safeName = sanitizeName(name);
        const jobPath = path.join(JOBS_DIR, safeName);

        if (fs.existsSync(jobPath)) {
            return res.status(409).json({ error: '任务已存在' });
        }

        // Create directory structure
        fs.mkdirSync(jobPath, { recursive: true });
        fs.mkdirSync(path.join(jobPath, 'output'), { recursive: true });
        fs.mkdirSync(path.join(jobPath, 'logs'), { recursive: true });
        fs.mkdirSync(path.join(jobPath, 'samples'), { recursive: true });

        // Copy template configs
        const { config, useFallback } = getDefaultConfig();
        fs.writeFileSync(path.join(jobPath, 'config.toml'), TOML.stringify(config), 'utf8');

        const datasetConfig = getDefaultDataset();
        fs.writeFileSync(path.join(jobPath, 'dataset.toml'), TOML.stringify(datasetConfig), 'utf8');

        // Copy sample prompts template
        const promptsTemplate = path.join(TEMPLATES_DIR, 'sample_prompts.txt');
        if (fs.existsSync(promptsTemplate)) {
            fs.copyFileSync(promptsTemplate, path.join(jobPath, 'sample_prompts.txt'));
        } else {
            fs.writeFileSync(path.join(jobPath, 'sample_prompts.txt'), '', 'utf8');
        }

        res.json({ name: safeName, path: jobPath, useFallback });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Get job config
app.get('/api/jobs/:name', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const configPath = path.join(jobPath, 'config.toml');
        const datasetPath = path.join(jobPath, 'dataset.toml');

        if (!fs.existsSync(configPath)) {
            return res.status(404).json({ error: '任务不存在' });
        }

        const config = TOML.parse(fs.readFileSync(configPath, 'utf8'));
        const dataset = fs.existsSync(datasetPath)
            ? TOML.parse(fs.readFileSync(datasetPath, 'utf8'))
            : getDefaultDataset();

        res.json({ name: req.params.name, config, dataset });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Update job config
app.put('/api/jobs/:name', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        if (!fs.existsSync(jobPath)) {
            return res.status(404).json({ error: '任务不存在' });
        }

        if (req.body.config) {
            const config = req.body.config;
            const na = config.network_arguments;
            if (na) {
                if (na.resume)          na.resume          = stripQuotes(na.resume);
                if (na.network_weights) na.network_weights = stripQuotes(na.network_weights);
            }
            fs.writeFileSync(path.join(jobPath, 'config.toml'), TOML.stringify(config), 'utf8');
        }
        if (req.body.dataset) {
            fs.writeFileSync(path.join(jobPath, 'dataset.toml'), TOML.stringify(req.body.dataset), 'utf8');
        }

        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Delete job
app.delete('/api/jobs/:name', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        if (runningJobs.has(req.params.name)) {
            return res.status(400).json({ error: '请先停止任务再删除' });
        }
        if (fs.existsSync(jobPath)) {
            fs.rmSync(jobPath, { recursive: true });
        }
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Clone job
app.post('/api/jobs/:name/clone', (req, res) => {
    try {
        const sourceName = sanitizeName(req.params.name);
        const sourcePath = getJobPath(sourceName);

        if (!fs.existsSync(sourcePath)) {
            return res.status(404).json({ error: '源任务不存在' });
        }

        let targetName = req.body.newName ? sanitizeName(req.body.newName) : null;

        // Auto-generate name if not provided
        if (!targetName) {
            targetName = `${sourceName}_copy`;
            let counter = 1;
            while (fs.existsSync(getJobPath(targetName))) {
                counter++;
                targetName = `${sourceName}_copy_${counter}`;
            }
        }

        const targetPath = getJobPath(targetName);
        if (fs.existsSync(targetPath)) {
            return res.status(409).json({ error: `任务「${targetName}」已存在` });
        }

        fs.mkdirSync(targetPath, { recursive: true });
        fs.mkdirSync(path.join(targetPath, 'output'), { recursive: true });
        fs.mkdirSync(path.join(targetPath, 'logs'), { recursive: true });
        fs.mkdirSync(path.join(targetPath, 'samples'), { recursive: true });

        // Copy config files
        ['dataset.toml', 'sample_prompts.txt'].forEach(file => {
            const src = path.join(sourcePath, file);
            if (fs.existsSync(src)) {
                fs.copyFileSync(src, path.join(targetPath, file));
            }
        });

        // Handle config.toml special case: update output_name
        const configSrc = path.join(sourcePath, 'config.toml');
        if (fs.existsSync(configSrc)) {
            let config = TOML.parse(fs.readFileSync(configSrc, 'utf8'));

            // Sync output_name with new job name
            if (!config.training_arguments) config.training_arguments = {};
            config.training_arguments.output_name = targetName;

            fs.writeFileSync(path.join(targetPath, 'config.toml'), TOML.stringify(config), 'utf8');
        }

        res.json({ success: true, name: targetName });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Prompts API ---

app.get('/api/jobs/:name/prompts', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const promptsPath = path.join(jobPath, 'sample_prompts.txt');
        if (!fs.existsSync(promptsPath)) {
            return res.json({ prompts: [] });
        }
        const text = fs.readFileSync(promptsPath, 'utf8').trim();
        const prompts = text ? text.split('\n').map(l => l.trim()).filter(l => l.length > 0) : [];
        res.json({ prompts });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.put('/api/jobs/:name/prompts', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const promptsPath = path.join(jobPath, 'sample_prompts.txt');
        const prompts = req.body.prompts || [];
        fs.writeFileSync(promptsPath, prompts.join('\n') + (prompts.length ? '\n' : ''), 'utf8');
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

let persistentGenProcess = null; // { process, port, jobName }
const GEN_SERVER_PORT = 5000; // Fixed port for now

// Kill all running jobs when the Node server itself exits
function killAllJobs() {
    for (const [, job] of runningJobs) {
        if (job.pid) {
            try {
                if (process.platform === 'win32') {
                    execFileSync('taskkill', ['/PID', String(job.pid), '/F', '/T'], {
                        stdio: 'ignore',
                        windowsHide: true
                    });
                } else {
                    try { process.kill(-job.pid, 'SIGKILL'); } catch (_) {
                        try { process.kill(job.pid, 'SIGKILL'); } catch (__) {}
                    }
                }
            } catch (_) {}
        }
    }
    // XPU-webui BEGIN: server 退出时连带清理打标进程树（t-22）
    if (captionManager.pid) {
        try {
            if (process.platform === 'win32') {
                execFileSync('taskkill', ['/PID', String(captionManager.pid), '/F', '/T'], {
                    stdio: 'ignore',
                    windowsHide: true
                });
            } else {
                try { process.kill(-captionManager.pid, 'SIGKILL'); } catch (_) {
                    try { process.kill(captionManager.pid, 'SIGKILL'); } catch (__) {}
                }
            }
        } catch (_) {}
    }
    // XPU-webui END
    if (persistentGenProcess && persistentGenProcess.process) {
        const pid = persistentGenProcess.process.pid;
        try {
            if (process.platform === 'win32') {
                execFileSync('taskkill', ['/PID', String(pid), '/F', '/T'], {
                    stdio: 'ignore',
                    windowsHide: true
                });
            } else {
                try { process.kill(-pid, 'SIGKILL'); } catch (_) {
                    try { process.kill(pid, 'SIGKILL'); } catch (__) {}
                }
            }
        } catch (_) {}
    }
}

for (const sig of ['exit', 'SIGINT', 'SIGTERM']) {
    process.on(sig, () => {
        killAllJobs();
        if (sig !== 'exit') process.exit(0);
    });
}

// Cross-platform process killer.
function killProcess(pid, gracefulMs = 8000) {
    return new Promise((resolve) => {
        if (process.platform === 'win32') {
            // taskkill /T kills the entire process tree on Windows.
            const k = spawn('taskkill', ['/PID', pid.toString(), '/F', '/T']);
            k.on('close', () => resolve());
            k.on('error', () => resolve());
            return;
        }

        // Linux/Mac: kill the entire process group
        const groupKill = (sig) => {
            try { process.kill(-pid, sig); } catch (_) {
                try { process.kill(pid, sig); } catch (__) {}
            }
        };

        if (gracefulMs <= 0) {
            groupKill('SIGKILL');
            resolve();
            return;
        }

        // SIGTERM -> give the training script a chance to flush the last checkpoint
        groupKill('SIGTERM');

        const timer = setTimeout(() => {
            groupKill('SIGKILL');
            resolve();
        }, gracefulMs);

        const poll = setInterval(() => {
            try {
                process.kill(pid, 0); // throws if pid is gone
            } catch (_) {
                clearInterval(poll);
                clearTimeout(timer);
                resolve();
            }
        }, 200);
    });
}

// --- Cross-platform venv/spawn helpers ---

const isWindows = process.platform === 'win32';
// WSL2: platform is 'linux' but explorer.exe is available via Windows interop
const isWSL = process.platform === 'linux' && !!process.env.WSL_DISTRO_NAME;

// Open a file path or URL in the system file manager / browser
function openNative(target, isUrl = false) {
    if (isWindows) {
        spawn('explorer', [target]);
    } else if (isWSL) {
        let winTarget;
        if (isUrl) {
            winTarget = target;
        } else if (/^[A-Za-z]:[\\\/]/.test(target)) {
            // Already a Windows-style path (e.g. C:\foo), pass directly to explorer
            winTarget = target;
        } else {
            // Linux path -> convert to Windows UNC path via wslpath
            winTarget = require('child_process').execSync(`wslpath -w "${target}"`).toString().trim();
        }
        spawn('explorer.exe', [winTarget]);
    } else if (process.platform === 'darwin') {
        spawn('open', [target]);
    } else {
        spawn('xdg-open', [target]);
    }
}

// Convert a Windows-style path to a WSL /mnt/... path when running under WSL
function toNativePath(p) {
    if (!isWSL || typeof p !== 'string' || p.trim() === '') return p;
    return p.replace(/^([A-Za-z]):[\\\/]/, (_, d) => `/mnt/${d.toLowerCase()}/`)
             .replace(/\\/g, '/');
}

// Recursively convert all string values in an object/array
function convertPathsInObject(obj) {
    if (typeof obj === 'string') return toNativePath(obj);
    if (Array.isArray(obj)) return obj.map(convertPathsInObject);
    if (obj && typeof obj === 'object') {
        const out = {};
        for (const k of Object.keys(obj)) out[k] = convertPathsInObject(obj[k]);
        return out;
    }
    return obj;
}

function getVenvPaths(venvPath) {
    if (isWindows) {
        return {
            activate: path.join(venvPath, 'Scripts', 'Activate.ps1'),
            accelerate: path.join(venvPath, 'Scripts', 'accelerate.exe'),
            python: path.join(venvPath, 'Scripts', 'python.exe'),
        };
    } else {
        return {
            activate: path.join(venvPath, 'bin', 'activate'),
            accelerate: path.join(venvPath, 'bin', 'accelerate'),
            python: path.join(venvPath, 'bin', 'python'),
        };
    }
}

function buildEnvVar(name, value) {
    return isWindows ? `$env:${name}='${value}';` : `export ${name}='${value}';`;
}

// Returns { gpuEnv, accelerateFlags, tpTrainCmd } or { error }
function buildLaunchConfig(gpuIds, mergedConfig, mergedConfigPath, jobArch) {
    const ta = mergedConfig.training_arguments || {};
    const mixedPrec = ta.mixed_precision || 'bf16';
    const mode = ta.multigpu_mode || (ta.deepspeed ? 'deepspeed' : (ta.use_fsdp ? 'fsdp' : 'ddp'));

    let gpuEnv = '';
    let accelerateFlags = '';
    let tpTrainCmd = null;

    if (gpuIds) {
        if (!/^[\d\s,]+$/.test(gpuIds))
            return { error: `GPU 编号格式无效："${gpuIds}"。请用英文逗号分隔数字（例如 "0,1"）。` };

        const validIds = gpuIds.split(',').map(s => s.trim()).filter(Boolean);
        if (validIds.some(id => isNaN(parseInt(id))))
            return { error: 'GPU 编号必须是有效数字。' };

        gpuEnv = buildEnvVar('CUDA_VISIBLE_DEVICES', validIds.join(','));
        // XPU: torch.xpu 不读 CUDA_VISIBLE_DEVICES（实测仍能枚举全部卡），
        // 英特尔后端走 Level Zero，必须用 ZE_AFFINITY_MASK 才能真隔离；两个都设，CUDA/NVIDIA 场景不受影响。
        gpuEnv += buildEnvVar('ZE_AFFINITY_MASK', validIds.join(','));

        if (validIds.length > 1) {
            if (mode === 'tp_sp') {
                const hasNet = !!(mergedConfig.network_arguments?.network_module);
                const tpScript = hasNet
                    ? jobArch.scripts?.train_network_tp_sp
                    : jobArch.scripts?.train_tp_sp;
                if (!tpScript) {
                    const modeLabel = hasNet ? 'LoRA TP/SP' : 'Full Finetune TP/SP';
                    return { error: `${modeLabel} 不支持「${jobArch.id || '当前'}」架构.` };
                }
                const n = validIds.length;
                const target = path.join(ROOT_DIR, tpScript);
                // Validate tp_backend against whitelist
                const allowedBackends = ['nccl', 'cuda_direct', 'gloo', 'mpi'];
                const rawBackend = ta.tp_backend || (isWindows ? 'gloo' : 'nccl');
                const tpBackend = allowedBackends.includes(rawBackend) ? rawBackend : (isWindows ? 'gloo' : 'nccl');
                tpTrainCmd = `python -m torch.distributed.run --nproc_per_node=${n} --master_addr 127.0.0.1 --master_port 29500 "${target}" --tp_degree ${n} --tp_backend ${tpBackend} --sequence_parallel --config_file="${mergedConfigPath}"`;

            } else if (mode === 'fsdp2') {
                const reshard = ta.fsdp2_reshard_after_forward ?? true;
                accelerateFlags = `--use_fsdp --fsdp_version 2 --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
                accelerateFlags += ` --fsdp_reshard_after_forward ${reshard ? 'true' : 'false'}`;
                if (ta.fsdp2_cpu_ram_efficient_loading)  accelerateFlags += ` --fsdp_sync_module_states true --fsdp_cpu_ram_efficient_loading true`;
                if (ta.fsdp2_offload_params)             accelerateFlags += ` --fsdp_offload_params true`;
                if (ta.fsdp2_activation_checkpointing)   accelerateFlags += ` --fsdp_activation_checkpointing true`;
                if (ta.fsdp2_auto_wrap_policy && ta.fsdp2_auto_wrap_policy !== 'NO_WRAP') {
                    accelerateFlags += ` --fsdp_auto_wrap_policy ${ta.fsdp2_auto_wrap_policy}`;
                    if (ta.fsdp2_auto_wrap_policy === 'SIZE_BASED_WRAP' && ta.fsdp2_min_num_params)
                        accelerateFlags += ` --fsdp_min_num_params ${ta.fsdp2_min_num_params}`;
                    if (ta.fsdp2_auto_wrap_policy === 'TRANSFORMER_BASED_WRAP') {
                        const cls = (ta.fsdp2_transformer_layer_cls_to_wrap || '').trim() || (jobArch.fsdp_transformer_cls || '');
                        if (cls) accelerateFlags += ` --fsdp_transformer_layer_cls_to_wrap "${cls}"`;
                    }
                }

            } else if (mode === 'fsdp') {
                accelerateFlags = `--use_fsdp --fsdp_version 1 --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
                accelerateFlags += ` --fsdp_sharding_strategy ${ta.fsdp_sharding_strategy || 1}`;
                // sync_module_states must accompany cpu_ram_efficient_loading
                if (ta.fsdp_cpu_ram_efficient_loading)   accelerateFlags += ` --fsdp_sync_module_states true --fsdp_cpu_ram_efficient_loading true`;
                if (ta.fsdp_offload_params)              accelerateFlags += ` --fsdp_offload_params true`;
                if (ta.fsdp_reshard_after_forward)       accelerateFlags += ` --fsdp_reshard_after_forward true`;
                if (ta.fsdp_activation_checkpointing)    accelerateFlags += ` --fsdp_activation_checkpointing true`;
                if (ta.fsdp_backward_prefetch)           accelerateFlags += ` --fsdp_backward_prefetch ${ta.fsdp_backward_prefetch}`;
                if (ta.fsdp_forward_prefetch)            accelerateFlags += ` --fsdp_forward_prefetch true`;
                if (ta.fsdp_use_orig_params === false)   accelerateFlags += ` --fsdp_use_orig_params false`;
                if (ta.fsdp_min_num_params)              accelerateFlags += ` --fsdp_min_num_params ${ta.fsdp_min_num_params}`;
                if (ta.fsdp_auto_wrap_policy) {
                    accelerateFlags += ` --fsdp_auto_wrap_policy ${ta.fsdp_auto_wrap_policy}`;
                    if (ta.fsdp_auto_wrap_policy === 'TRANSFORMER_BASED_WRAP') {
                        const cls = (ta.fsdp_transformer_layer_cls_to_wrap || '').trim() || (jobArch.fsdp_transformer_cls || '');
                        if (cls) accelerateFlags += ` --fsdp_transformer_layer_cls_to_wrap "${cls}"`;
                    }
                }

            } else if (mode === 'deepspeed') {
                accelerateFlags = `--use_deepspeed --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
                const zeroStage = Number.isFinite(Number(ta.zero_stage)) ? Number(ta.zero_stage) : 2;
                accelerateFlags += ` --zero_stage ${zeroStage}`;
                if (ta.offload_optimizer_device) {
                    accelerateFlags += ` --offload_optimizer_device ${ta.offload_optimizer_device}`;
                }
                if (ta.offload_optimizer_device === 'nvme' && ta.offload_optimizer_nvme_path) {
                    accelerateFlags += ` --offload_optimizer_nvme_path "${ta.offload_optimizer_nvme_path}"`;
                }
                if (ta.offload_param_device) {
                    accelerateFlags += ` --offload_param_device ${ta.offload_param_device}`;
                }
                if (ta.offload_param_device === 'nvme' && ta.offload_param_nvme_path) {
                    accelerateFlags += ` --offload_param_nvme_path "${ta.offload_param_nvme_path}"`;
                }
                if (ta.zero3_init_flag) {
                    accelerateFlags += ' --zero3_init_flag true';
                }
                if (ta.zero3_save_16bit_model) {
                    accelerateFlags += ' --zero3_save_16bit_model true';
                }

            } else {
                accelerateFlags = `--multi_gpu --num_processes ${validIds.length} --mixed_precision ${mixedPrec}`;
            }
        } else {
            accelerateFlags = `--mixed_precision ${mixedPrec}`;
        }
    }

    if (ta.torch_compile && mode !== 'tp_sp' && mode !== 'fsdp2')
        accelerateFlags += ' --dynamo_backend inductor';

    return { gpuEnv, accelerateFlags, tpTrainCmd };
}

const MSVC_VCVARS = (() => {
    if (!isWindows) return null;
    const guesses = [
        'C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Auxiliary/Build/vcvars64.bat',
        'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat',
        'C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat',
        'C:/Program Files/Microsoft Visual Studio/2022/Professional/VC/Auxiliary/Build/vcvars64.bat',
        'C:/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Auxiliary/Build/vcvars64.bat',
        'C:/Program Files/Microsoft Visual Studio/2026/Community/VC/Auxiliary/Build/vcvars64.bat',
    ];
    try {
        const vswhere = 'C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe';
        if (fs.existsSync(vswhere)) {
            const out = execFileSync(vswhere, [
                '-latest', '-products', '*',
                '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                '-property', 'installationPath'
            ], { encoding: 'utf8', timeout: 15000 }).trim().split(/\r?\n/)[0];
            if (out) {
                const candidate = path.join(out, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat');
                if (fs.existsSync(candidate)) return candidate;
            }
        }
    } catch (e) {
        // vswhere 不可用时回退到固定路径探测
    }
    for (const g of guesses) if (fs.existsSync(g)) return g;
    return null;
})();
if (isWindows) {
    console.log(MSVC_VCVARS
        ? `[msvc] 训练将加载 MSVC 环境：${MSVC_VCVARS}`
        : '[msvc] 未找到 vcvars64.bat，bitsandbytes 8bit 优化器可能无法编译内核（用 AdamW 可绕过）');
}

function buildShellScript(activatePath, envVars, command) {
    if (isWindows) {
        // XPU 上 bitsandbytes 的 8bit 优化器走 Triton Intel 后端，首次调用要现场编译 driver.c，
        // 必须有 cl.exe + INCLUDE/LIB。这里在启动脚本里跑一遍 vcvars64 并把环境变量导回 PS。
        const msvcBlock = MSVC_VCVARS ? [
            `$__vcvars = '${MSVC_VCVARS}';`,
            `if (Test-Path -LiteralPath $__vcvars) {`,
            '  cmd /c "call `"$__vcvars`" >nul 2>&1 & set" | ForEach-Object {',
            `    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path ("env:" + $matches[1]) -Value $matches[2] }`,
            '  };',
            '  $__cl = (Get-Command cl -ErrorAction SilentlyContinue).Source;',
            `  if ($__cl) { $env:CC = ($__cl -replace 'cl\\.exe$', 'cl.EXE'); $env:CXX = $env:CC }`,
            '}',
        ].join('\n') : '';
        return `& "${activatePath}";\n${envVars}\n${msvcBlock}\n${command}`;
    } else {
        return `source "${activatePath}"\n${envVars}\n${command}`;
    }
}

function spawnShell(script, cwd) {
    if (isWindows) {
        // 绝对路径：服务从精简 PATH 启动时 spawn('powershell') 会 ENOENT
        const psExe = fs.existsSync('C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe')
            ? 'C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe'
            : 'powershell';
        return spawn(psExe, ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', script], {
            cwd,
            stdio: ['pipe', 'pipe', 'pipe']
        });
    } else {
        return spawn('bash', ['-c', script], {
            cwd,
            stdio: ['pipe', 'pipe', 'pipe'],
            detached: true
        });
    }
}

function killPersistentGen() {
    if (persistentGenProcess) {
        console.log(`Stop persistent gen server (PID: ${persistentGenProcess.process.pid})`);
        try {
            // Try graceful stop via API first
            fetch(`http://localhost:${persistentGenProcess.port}/stop`, { method: 'POST' }).catch(() => { });

            // Force kill after short delay
            setTimeout(() => {
                if (persistentGenProcess && persistentGenProcess.process) {
                    killProcess(persistentGenProcess.process.pid);
                    persistentGenProcess = null;
                }
            }, 1000);
        } catch (e) {
            persistentGenProcess = null;
        }
    }
}

app.post('/api/jobs/:name/unload', (req, res) => {
    try {
        if (persistentGenProcess) {
            killPersistentGen();
            res.json({ success: true, message: "模型已卸载" });
        } else {
            res.json({ success: true, message: "没有已加载的模型" });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/train/stop', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const job = runningJobs.get(jobName);

        if (!job) {
            return res.status(400).json({ error: '任务未在运行' });
        }

        runningJobs.delete(jobName);
        broadcastStatus(jobName, 'stopping');

        if (job.pid) {
            killProcess(job.pid, 8000).catch(() => {});
        }

        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/tensorboard/stop', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const tb = tbProcesses.get(jobName);

        if (!tb) {
            return res.json({ success: true, message: 'Not running' });
        }

        if (tb.pid) {
            await killProcess(tb.pid);
        }

        tbProcesses.delete(jobName);
        res.json({ success: true });

    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});


app.get('/api/jobs/:name/checkpoints', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const outputDir = path.join(jobPath, 'output');
        if (!fs.existsSync(outputDir)) return res.json([]);

        const files = fs.readdirSync(outputDir)
            .filter(f => f.endsWith('.safetensors'))
            .map(f => {
                const stat = fs.statSync(path.join(outputDir, f));
                return { name: f, path: path.join(outputDir, f), mtime: stat.mtimeMs };
            })
            .sort((a, b) => b.mtime - a.mtime);

        res.json(files);
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/generate', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        if (runningJobs.has(jobName)) {
            return res.status(400).json({ error: '任务正在运行，请先停止。' });
        }

        const jobPath = getJobPath(jobName);
        const configPath = path.join(jobPath, 'config.toml');

        if (!fs.existsSync(configPath)) {
            return res.status(404).json({ error: '任务不存在' });
        }

        // Merged config for paths/args
        const mergedConfig = buildTrainingConfig(jobName, jobPath);

        const outputDir = path.join(jobPath, 'output');
        const promptsPath = path.join(jobPath, 'sample_prompts.txt');

        if (!fs.existsSync(promptsPath) || fs.readFileSync(promptsPath, 'utf8').trim().length === 0) {
            return res.status(400).json({ error: '没有找到采样提示词，请先在「提示词」页添加。' });
        }

        const globalConfig = getGlobalConfig();
        const venvPath = toNativePath(globalConfig.venv_path || path.join(ROOT_DIR, 'venv'));
        const venv = getVenvPaths(venvPath);

        // Resolve architecture from job config
        const genArch = getArchForJob(mergedConfig);
        const genScript = path.join(ROOT_DIR, genArch.scripts.generate);

        // Extract args
        const mArgs = mergedConfig.model_arguments;
        const tArgs = mergedConfig.training_arguments;
        const archSection = mergedConfig[genArch.training_section] || {};

        // Read config to check for GPU IDs - prefer gen-specific GPU selection
        let gpuEnv = '';
        const genGpuIds = req.body.gen_gpu_ids || '';
        const rawConfig = TOML.parse(fs.readFileSync(configPath, 'utf8'));
        const configGpuIds = rawConfig.gpu_ids ? rawConfig.gpu_ids.toString().trim() : '';

        const currentGpuIdsRaw = genGpuIds || configGpuIds;
        const genGpuIdsNormalized = currentGpuIdsRaw.split(',').map(s => s.trim()).filter(s => s.length > 0).sort().join(',');

        if (genGpuIdsNormalized) {
            if (/^[\d\s,]+$/.test(genGpuIdsNormalized)) {
                gpuEnv = buildEnvVar('CUDA_VISIBLE_DEVICES', genGpuIdsNormalized);
                gpuEnv += buildEnvVar('ZE_AFFINITY_MASK', genGpuIdsNormalized);
                console.log(`[Gen] Using GPU isolation: ${gpuEnv}`);
            }
        }

        // Build model path args from registry
        const args = [];
        for (const [configKey, pathDef] of Object.entries(genArch.global_paths)) {
            const val = mArgs[pathDef.cli_flag] || '';
            args.push(`--${pathDef.cli_flag}="${val}"`);
        }

        // Add common args
        args.push(
            `--sample_prompts="${promptsPath}"`,
            `--output_dir="${outputDir}"`,
            `--output_name="${tArgs.output_name || 'baseline'}"`,
            `--mixed_precision="${tArgs.mixed_precision || 'bf16'}"`,
            `--seed=${tArgs.seed || 42}`
        );

        // Add architecture-specific gen params from registry defaults + job overrides
        for (const [paramKey, paramDef] of Object.entries(genArch.gen_params || {})) {
            const val = req.body[paramKey] ?? archSection[paramKey] ?? paramDef.default;
            if (paramDef.type === 'text') {
                if (val) args.push(`--${paramDef.cli_flag}="${val}"`);
            } else {
                args.push(`--${paramDef.cli_flag}=${val}`);
            }
        }

        // Attention support
        if (req.body.flash_attn) {
            args.push('--flash_attn');
        } else if (req.body.sage_attn) {
            args.push('--sage_attn');
        }

        // Multi-GPU model sharding support
        const genGpuCount = genGpuIdsNormalized ? genGpuIdsNormalized.split(',').length : 0;
        let genAccelerateFlags = '';
        if (genGpuCount > 1) {
            const multiGpuMode = req.body.gen_multi_gpu_mode || 'parallel_cfg';
            args.push(`--device_map=${multiGpuMode}`);
            // Force single process -> both modes run one process across all GPUs
            genAccelerateFlags = '--num_processes 1';
        }

        // LoRA support
        if (req.body.network_weights) {
            const nw = stripQuotes(req.body.network_weights);
            args.push(`--network_weights="${nw}"`);
            args.push(`--network_mul=${req.body.network_mul || 1.0}`);
        }

        const keepLoaded = req.body.keep_loaded === true;

        // Ensure logs dir exists
        const logsDir = path.join(jobPath, 'logs');
        if (!fs.existsSync(logsDir)) fs.mkdirSync(logsDir, { recursive: true });

        // Logic for Persistent vs One-Shot
        if (keepLoaded) {
            const multiGpuMode = req.body.gen_multi_gpu_mode || 'parallel_cfg';
            const flashAttn = req.body.flash_attn || false;

            if (persistentGenProcess && (
                persistentGenProcess.jobName !== jobName ||
                persistentGenProcess.gpuIds !== genGpuIdsNormalized ||
                persistentGenProcess.multiGpuMode !== multiGpuMode
            )) {
                console.log("Configuration changed, restarting persistent server...");
                killPersistentGen();
            }

            if (!persistentGenProcess) {
                const port = await findAvailablePort(GEN_SERVER_PORT);
                args.push(`--server_port=${port}`);

                const envVars = [
                    buildEnvVar('PYTHONIOENCODING', 'utf-8'),
                    buildEnvVar('PYTHONUTF8', '1'),
                    buildEnvVar('LOG_LEVEL', 'DEBUG'),
                    gpuEnv
                ].filter(Boolean).join('\n');
                const launchCmd = `python -m accelerate.commands.launch --num_cpu_threads_per_process 1 ${genAccelerateFlags} "${genScript}" ${args.join(' ')}`;
                const script = buildShellScript(venv.activate, envVars, launchCmd);

                console.log("Starting persistent generation server...");
                const proc = spawnShell(script, ROOT_DIR);

                persistentGenProcess = {
                    process: proc, port, jobName,
                    gpuIds: genGpuIdsNormalized,
                    multiGpuMode: multiGpuMode,
                    flashAttn: req.body.flash_attn || false,
                    sageAttn: req.body.sage_attn || false
                };

                // Stream output
                const logFileName = `gen_server_${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
                const logStream = fs.createWriteStream(path.join(logsDir, logFileName), { flags: 'a' });

                const appendLog = (data) => {
                    const text = data.toString();
                    logStream.write(text);
                    broadcastLog(jobName, text);
                };
                proc.stdout.on('data', appendLog);
                proc.stderr.on('data', appendLog);

                proc.on('close', (code) => {
                    console.log(`Persistent server exited with code ${code}`);
                    if (persistentGenProcess && persistentGenProcess.process === proc) {
                        persistentGenProcess = null;
                    }
                });

                // Wait for server to be ready (ping loop)
                let attempts = 0;
                while (attempts < 60) { // 60s timeout
                    await new Promise(r => setTimeout(r, 1000));
                    try {
                        const ping = await fetch(`http://localhost:${port}/ping`);
                        if (ping.ok) break;
                    } catch (e) { }
                    attempts++;
                }
                if (attempts >= 60) {
                    killPersistentGen();
                    return res.status(500).json({ error: "常驻生成服务启动失败（超时）" });
                }
            }

            // Send generation request
            const payload = {
                sample_prompts: promptsPath,
                network_weights: req.body.network_weights ? stripQuotes(req.body.network_weights) : null,
                network_mul: req.body.network_mul || 1.0,
                flash_attn: req.body.flash_attn || false,
                sage_attn: req.body.sage_attn || false
            };

            const response = await fetch(`http://localhost:${persistentGenProcess.port}/generate`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const result = await response.json();

            if (!result.success) throw new Error(result.error);

            res.json({ success: true, message: "生成完成（服务保持运行）" });
            return;

        } else {
            // One-shot mode requested
            if (persistentGenProcess) {
                killPersistentGen();
            }

            // Standard One-Shot Logic
            const oneShotEnvVars = [
                buildEnvVar('PYTHONIOENCODING', 'utf-8'),
                buildEnvVar('PYTHONUTF8', '1'),
                gpuEnv
            ].filter(Boolean).join('\n');
            const oneShotCmd = `python -m accelerate.commands.launch --num_cpu_threads_per_process 1 ${genAccelerateFlags} "${genScript}" ${args.join(' ')}`;
            const oneShotScript = buildShellScript(venv.activate, oneShotEnvVars, oneShotCmd);

            const oneShotProc = spawnShell(oneShotScript, ROOT_DIR);

            // Write logs to file
            const oneShotLogFileName = `gen_${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
            const oneShotLogStream = fs.createWriteStream(path.join(logsDir, oneShotLogFileName), { flags: 'a' });

            const oneShotAppendLog = (data) => {
                const text = data.toString();
                oneShotLogStream.write(text);
                broadcastLog(jobName, text);
            };

            oneShotProc.stdout.on('data', oneShotAppendLog);
            oneShotProc.stderr.on('data', oneShotAppendLog);

            // Prevent crashes on stream errors
            oneShotProc.stdout.on('error', (err) => console.error(`[Gen/stdout] ${err.message}`));
            oneShotProc.stderr.on('error', (err) => console.error(`[Gen/stderr] ${err.message}`));
            oneShotLogStream.on('error', (err) => console.error(`[Gen/LogFile] ${err.message}`));

            oneShotProc.on('close', (code) => {
                const msg = `\n--- 生成结束（退出码：${code}）---\n`;
                oneShotLogStream.write(msg);
                oneShotLogStream.end();
                broadcastLog(jobName, msg);
                runningJobs.delete(jobName);
                broadcastStatus(jobName, 'idle');
            });

            runningJobs.set(jobName, {
                process: oneShotProc,
                pid: oneShotProc.pid,
                startTime: Date.now(),
                type: 'generation',
                gpuIds: currentGpuIdsRaw
            });

            broadcastStatus(jobName, 'generating');
            res.json({ success: true, pid: oneShotProc.pid });


        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Training Control ---

app.post('/api/jobs/:name/train/start', async (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const jobPath = getJobPath(jobName);
        const configPath = path.join(jobPath, 'config.toml');

        if (!fs.existsSync(configPath)) {
            return res.status(404).json({ error: '任务不存在' });
        }
        if (runningJobs.has(jobName)) {
            return res.status(400).json({ error: 'Job already running' });
        }
        // XPU-webui BEGIN: GPU 互斥——打标运行中拒绝开始训练（t-22）
        if (captionManager.state === 'running' || captionManager.state === 'stopping') {
            return res.status(400).json({
                error: '打标正在运行中，无法开始训练：二者共用 GPU，请等打标完成或在「打标」标签页停止打标'
            });
        }
        // XPU-webui END

        // Auto-kill persistent gen server to free VRAM
        if (persistentGenProcess) {
            console.log("Stopping persistent generation server before training...");
            killPersistentGen();
        }

        // XPU-webui BEGIN: parse raw job config once; model_type drives Anima/SDXL branch (t-21)
        // 旧任务 config.toml 无 model_type 字段 → 默认 anima，行为与接线前逐字一致
        let rawJobConfig = {};
        try {
            rawJobConfig = TOML.parse(fs.readFileSync(configPath, 'utf8'));
        } catch (err) {
            rawJobConfig = {};
        }
        const modelType = rawJobConfig.model_type === 'sdxl'
            ? 'sdxl'
            : rawJobConfig.model_type === 'moss'
                ? 'moss'
                : 'anima';
        // XPU-webui END

        // Build merged config and write to temp file
        // XPU-webui BEGIN: SDXL 走独立 merged config（字段集 = benchmarks/sdxl_smoke.toml，t-18）（t-21）
        const mergedConfig = modelType === 'sdxl'
            ? buildSdxlTrainingConfig(jobName, jobPath, rawJobConfig)
            : modelType === 'moss'
                ? rawJobConfig
                : buildTrainingConfig(jobName, jobPath, rawJobConfig);
        if (modelType === 'sdxl') {
            const pretrained = mergedConfig.model_arguments?.pretrained_model_name_or_path;
            if (!pretrained) {
                return res.status(400).json({ error: 'SDXL 任务需要先在任务头部选择底模，再开始训练' });
            }
            if (!fs.existsSync(toNativePath(pretrained))) {
                return res.status(400).json({ error: `底模文件不存在：${pretrained}` });
            }
        }
        // XPU-webui END
        // XPU-webui BEGIN: Anima 必填字段服务端兜底（t-21 扩展需求④）——
        // 任务 config 带 model_arguments（新 UI 保存）时三项必填，空则明确中文报错；
        // 旧任务无 model_arguments → 继续走全局配置，行为与接线前一致，不校验。
        if (modelType === 'anima' && rawJobConfig.model_arguments && typeof rawJobConfig.model_arguments === 'object') {
            const requiredPaths = [
                ['dit_path', 'DiT 底模'],
                ['qwen3_path', '文本编码器（Qwen3）'],
                ['vae_path', 'VAE']
            ];
            for (const [key, label] of requiredPaths) {
                const v = stripQuotes(String(rawJobConfig.model_arguments[key] ?? '')).trim();
                if (!v) {
                    return res.status(400).json({ error: `Anima 训练需要先在任务头部填写「${label}」路径，再开始训练` });
                }
                if (!fs.existsSync(toNativePath(v))) {
                    console.warn(`[t-21] Anima ${label} 路径不存在（仍允许启动训练，由训练脚本报错）：${v}`);
                }
            }
        }
        // XPU-webui END
        // MOSS-Image：权重目录 + 数据集必须存在；权重不进整合包，由用户自选
        if (modelType === 'moss') {
            const m = rawJobConfig.moss_arguments || {};
            const w = stripQuotes(String(m.weights || '')).trim();
            const ds = stripQuotes(String(m.dataset || '')).trim();
            if (!w) return res.status(400).json({ error: 'MOSS 任务需要先在任务头部填写 MOSS-Image 权重目录' });
            if (!fs.existsSync(toNativePath(w))) return res.status(400).json({ error: `MOSS 权重目录不存在：${w}` });
            const missingSub = ['transformer', 'text_encoder', 'vae'].filter(
                (sub) => !fs.existsSync(path.join(toNativePath(w), sub))
            );
            if (missingSub.length) {
                return res.status(400).json({
                    error: `MOSS 权重目录缺少子目录：${missingSub.join('、')}（需要 Diffusers 目录结构 transformer/ text_encoder/ vae/）`
                });
            }
            if (!ds) return res.status(400).json({ error: 'MOSS 任务需要先在「数据集」标签页选择图片目录' });
            if (!fs.existsSync(toNativePath(ds))) return res.status(400).json({ error: `数据集目录不存在：${ds}` });
        }

        // TP/SP: strip options that are incompatible with the TP training script.
        const launchMode = mergedConfig.training_arguments?.multigpu_mode
            || (mergedConfig.training_arguments?.deepspeed ? 'deepspeed' : (mergedConfig.training_arguments?.use_fsdp ? 'fsdp' : 'ddp'));
        if (launchMode === 'tp_sp' && mergedConfig.training_arguments) {
            mergedConfig.training_arguments.sequence_parallel = true;
            // Normalize tp_degree with NaN guard
            let tp = Number(mergedConfig.training_arguments.tp_degree || 2);
            if (!Number.isFinite(tp)) tp = 2;
            mergedConfig.training_arguments.tp_degree = Math.max(2, tp);
            // Validate tp_backend against whitelist
            const allowedBackends = ['nccl', 'cuda_direct', 'gloo', 'mpi'];
            const rawBackend = mergedConfig.training_arguments.tp_backend || (isWindows ? 'gloo' : 'nccl');
            mergedConfig.training_arguments.tp_backend = allowedBackends.includes(rawBackend) ? rawBackend : (isWindows ? 'gloo' : 'nccl');
            delete mergedConfig.training_arguments.use_cuda_direct;
            delete mergedConfig.training_arguments.save_state;
            delete mergedConfig.training_arguments.save_state_on_train_end;
            delete mergedConfig.training_arguments.save_last_n_steps_state;
            delete mergedConfig.training_arguments.save_last_n_epochs_state;
        } else if (mergedConfig.training_arguments) {
            delete mergedConfig.training_arguments.no_fuse_qkv;
            delete mergedConfig.training_arguments.tp_backend;
            delete mergedConfig.training_arguments.tp_degree;
            delete mergedConfig.training_arguments.sequence_parallel;
        }

        if (mergedConfig.training_arguments && launchMode !== 'deepspeed') {
            delete mergedConfig.training_arguments.deepspeed;
            delete mergedConfig.training_arguments.zero_stage;
            delete mergedConfig.training_arguments.offload_optimizer_device;
            delete mergedConfig.training_arguments.offload_optimizer_nvme_path;
            delete mergedConfig.training_arguments.offload_param_device;
            delete mergedConfig.training_arguments.offload_param_nvme_path;
            delete mergedConfig.training_arguments.zero3_init_flag;
            delete mergedConfig.training_arguments.zero3_save_16bit_model;
            delete mergedConfig.training_arguments.fp16_master_weights_and_gradients;
        } else if (mergedConfig.training_arguments) {
            mergedConfig.training_arguments.deepspeed = true;
        }

        // Convert Windows paths to WSL paths when running under WSL
        if (isWSL) {
            // Convert all paths in merged config (model paths, output dirs, etc.)
            const converted = convertPathsInObject(mergedConfig);
            // Also convert image_dir entries inside dataset.toml -> write a WSL version
            const datasetPath = path.join(jobPath, 'dataset.toml');
            if (fs.existsSync(datasetPath)) {
                const datasetRaw = TOML.parse(fs.readFileSync(datasetPath, 'utf8'));
                const datasetConverted = convertPathsInObject(datasetRaw);
                const mergedDatasetPath = path.join(jobPath, '_merged_dataset.toml');
                fs.writeFileSync(mergedDatasetPath, TOML.stringify(datasetConverted), 'utf8');
                if (converted.dataset_arguments) {
                    converted.dataset_arguments.dataset_config = mergedDatasetPath;
                }
            }
            Object.assign(mergedConfig, converted);
        }

        const mergedConfigPath = path.join(jobPath, '_merged_config.toml');
        // MOSS：输出目录固定落在任务 output/ 下（用户不需要手填）
        if (modelType === 'moss' && mergedConfig.moss_arguments) {
            mergedConfig.moss_arguments.output_dir = path.join(jobPath, 'output').replace(/\\/g, '/');
        }
        fs.writeFileSync(mergedConfigPath, TOML.stringify(mergedConfig), 'utf8');

        // Ensure output dirs exist
        const outputDir = path.join(jobPath, 'output');
        const logsDir = path.join(jobPath, 'logs');
        if (!fs.existsSync(outputDir)) fs.mkdirSync(outputDir, { recursive: true });
        if (!fs.existsSync(logsDir)) fs.mkdirSync(logsDir, { recursive: true });

        // Get venv path from global config
        const globalConfig = getGlobalConfig();
        const venvPath = toNativePath(globalConfig.venv_path || path.join(ROOT_DIR, 'venv'));
        const venv = getVenvPaths(venvPath);

        const jobArch = getArchForJob(mergedConfig);
        const hasNetwork = !!(mergedConfig.network_arguments && mergedConfig.network_arguments.network_module);

        let currentGpuIds = '';
        // XPU-webui BEGIN: reuse rawJobConfig parsed above for GPU options (t-21)
        currentGpuIds = rawJobConfig.gpu_ids ? rawJobConfig.gpu_ids.toString().trim() : '';
        // MOSS-Image：卡位来自 moss_arguments.devices（默认 0），只跑单卡
        if (modelType === 'moss') {
            const devs = rawJobConfig.moss_arguments?.devices;
            const dev = Array.isArray(devs) && devs.length ? String(devs[0]).trim() : '0';
            currentGpuIds = /^\d+$/.test(dev) ? dev : '0';
        }
        // XPU-webui END

        const launch = buildLaunchConfig(currentGpuIds, mergedConfig, mergedConfigPath, jobArch);
        if (launch.error) return res.status(400).json({ error: launch.error });
        const { gpuEnv, accelerateFlags, tpTrainCmd } = launch;

        const resolvedMode = mergedConfig.training_arguments?.multigpu_mode
            || (mergedConfig.training_arguments?.deepspeed ? 'deepspeed' : (mergedConfig.training_arguments?.use_fsdp ? 'fsdp' : 'ddp'));

        let trainCmd;
        if (resolvedMode === 'tp_sp' && tpTrainCmd) {
            trainCmd = tpTrainCmd;
        // MOSS-Image：独立 venv_moss + moss_train.py；默认先建离线缓存再训练
        } else if (modelType === 'moss') {
            const mossPython = path.join(ROOT_DIR, 'venv_moss', 'Scripts', 'python.exe');
            const mossRunner = path.join(ROOT_DIR, 'moss_train.py');
            if (!fs.existsSync(mossPython)) {
                return res.status(400).json({ error: '未找到 venv_moss 环境：请先安装 MOSS-Image 训练环境' });
            }
            const rawStage = mergedConfig.moss_arguments?.stage || 'all';
            const stage = ['cache', 'train', 'all'].includes(rawStage) ? rawStage : 'all';
            trainCmd = `& "${mossPython}" -u "${mossRunner}" --config "${mergedConfigPath}" --stage ${stage}`;
        // XPU-webui BEGIN: SDXL spawns sdxl_train_network.py（单 GPU 直跑，多 GPU 走 accelerate ddp）（t-21）
        } else if (modelType === 'sdxl') {
            const sdxlTargetScript = path.join(ROOT_DIR, 'sdxl_train_network.py');
            const needsSdxlLauncher = accelerateFlags.trim().length > 0;
            trainCmd = needsSdxlLauncher
                ? `python -u -m accelerate.commands.launch --num_cpu_threads_per_process 1 ${accelerateFlags} "${sdxlTargetScript}" --config_file="${mergedConfigPath}"`
                : `python -u "${sdxlTargetScript}" --config_file="${mergedConfigPath}"`;
        // XPU-webui END
        } else {
            const scriptName = hasNetwork ? jobArch.scripts.train_network : jobArch.scripts.train;
            const targetScript = path.join(ROOT_DIR, scriptName);
            // Single-GPU runs skip the accelerate launcher: it only adds a supervisor
            // process that can die on Windows and masks the real exit code.
            const needsLauncher = accelerateFlags.trim().length > 0;
            trainCmd = needsLauncher
                ? `python -u -m accelerate.commands.launch --num_cpu_threads_per_process 1 ${accelerateFlags} "${targetScript}" --config_file="${mergedConfigPath}"`
                : `python -u "${targetScript}" --config_file="${mergedConfigPath}"`;
        }

        // Spawn training process
        const isMultiGpu = currentGpuIds && currentGpuIds.split(',').map(s => s.trim()).filter(s => s.length > 0).length > 1;
        const trainEnvVars = [
            buildEnvVar('PYTHONIOENCODING', 'utf-8'),
            buildEnvVar('PYTHONUTF8', '1'),
            buildEnvVar('TOKENIZERS_PARALLELISM', 'false'),
            gpuEnv,
            mergedConfig.training_arguments?.step_profile ? buildEnvVar('STEP_PROFILE', '1') : '',
            mergedConfig.training_arguments?.profile_microbatch ? buildEnvVar('PROFILE_MICROBATCH', '1') : '',
            (isWindows && isMultiGpu) ? buildEnvVar('USE_LIBUV', '0') : '',
            (isWindows && isMultiGpu) ? buildEnvVar('MASTER_ADDR', '127.0.0.1') : '',
            (isWindows && isMultiGpu) ? buildEnvVar('MASTER_PORT', '29500') : ''
        ].filter(Boolean).join('\n');
        // 去掉重复 BOM：PS 5.1 会把第二个 BOM 当普通字符 `?`，首行变成 `?& "…"` → AmpersandNotAllowed
        const trainScript = buildShellScript(venv.activate, trainEnvVars, trainCmd).replace(/^\uFEFF+/, '');

        const scriptPath = path.join(jobPath, isWindows ? 'launch_command.ps1' : 'launch_command.sh');
        // Windows 必须保留且只保留一个 BOM（中文路径在 PS 5.1 下靠它按 UTF-8 解码）
        fs.writeFileSync(scriptPath, isWindows ? '\uFEFF' + trainScript : trainScript, 'utf8');
        console.log(`\n--- Training Launch Command for ${jobName} ---`);
        console.log(trainScript);
        console.log("----------------------------------------------\n");

        const proc = spawnShell(trainScript, ROOT_DIR);

        const logBuffer = [];
        const MAX_LOG_LINES = 5000;

        // Write logs to file
        const logFileName = `train_${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
        const logStream = fs.createWriteStream(path.join(logsDir, logFileName), { flags: 'a' });

        const appendLog = (data) => {
            const text = data.toString();
            logBuffer.push(text);
            if (logBuffer.length > MAX_LOG_LINES) logBuffer.shift();
            logStream.write(text);
            broadcastLog(jobName, text);
        };

        proc.stdout.on('data', appendLog);
        proc.stderr.on('data', appendLog);

        // Prevent crashes on stream errors
        proc.stdout.on('error', (err) => console.error(`[Train/stdout] ${err.message}`));
        proc.stderr.on('error', (err) => console.error(`[Train/stderr] ${err.message}`));
        logStream.on('error', (err) => console.error(`[Train/LogFile] ${err.message}`));

        proc.on('close', (code) => {
            const msg = `\n--- 训练${code === 0 ? '完成' : '已停止'}（退出码：${code}）---\n`;
            logStream.write(msg);
            logStream.end();
            appendLog(Buffer.from(msg));
            runningJobs.delete(jobName);
            broadcastStatus(jobName, 'idle');
        });

        proc.on('error', (err) => {
            appendLog(Buffer.from(`\n错误：${err.message}\n`));
            runningJobs.delete(jobName);
            broadcastStatus(jobName, 'idle');
        });

        runningJobs.set(jobName, {
            process: proc,
            pid: proc.pid,
            startTime: Date.now(),
            logBuffer,
            type: 'training',
            gpuIds: currentGpuIds
        });

        broadcastStatus(jobName, 'running');
        res.json({ success: true, pid: proc.pid });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});


app.get('/api/jobs/:name/train/status', (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const isRunning = runningJobs.has(jobName);
        res.json({ running: isRunning });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- TensorBoard API ---

const tbProcesses = new Map(); // jobName -> { process, port }
let nextTbPort = 6006;

app.post('/api/jobs/:name/tensorboard', (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const jobPath = getJobPath(jobName);
        const logsDir = path.join(jobPath, 'logs');

        if (tbProcesses.has(jobName)) {
            const tb = tbProcesses.get(jobName);
            // 用 127.0.0.1：本机 localhost 先解析到 ::1，而 TensorBoard 绑 0.0.0.0（仅 IPv4）
            return res.json({ success: true, port: tb.port, url: `http://127.0.0.1:${tb.port}` });
        }

        if (!fs.existsSync(logsDir)) {
            fs.mkdirSync(logsDir, { recursive: true });
        }

        // Get venv path
        const globalConfig = getGlobalConfig();
        const venvPath = toNativePath(globalConfig.venv_path || path.join(ROOT_DIR, 'venv'));
        const venv = getVenvPaths(venvPath);

        const port = nextTbPort++;

        const tbCmd = `python -m tensorboard.main --logdir="${logsDir}" --port=${port} --host=0.0.0.0`;
        const tbScript = buildShellScript(venv.activate, '', tbCmd);
        const proc = spawnShell(tbScript, ROOT_DIR);

        proc.stderr.on('data', (data) => {
            const text = data.toString();
            console.log(`[TensorBoard/${jobName}] ${text.trim()}`);
        });

        proc.on('close', (code) => {
            console.log(`[TensorBoard/${jobName}] Exited with code ${code}`);
            tbProcesses.delete(jobName);
        });

        tbProcesses.set(jobName, { process: proc, port, pid: proc.pid });

        res.json({ success: true, port, url: `http://127.0.0.1:${port}` });

    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});


app.get('/api/jobs/:name/tensorboard/status', (req, res) => {
    try {
        const jobName = sanitizeName(req.params.name);
        const tb = tbProcesses.get(jobName);
        if (tb) {
            res.json({ running: true, port: tb.port, url: `http://127.0.0.1:${tb.port}` });
        } else {
            res.json({ running: false });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Samples API ---

function collectImages(dir, relBase, jobName) {
    const images = [];
    if (!fs.existsSync(dir)) return images;
    fs.readdirSync(dir, { withFileTypes: true }).forEach(entry => {
        const fullPath = path.join(dir, entry.name);
        if (entry.isDirectory()) {
            // Recurse into subdirectories (e.g. output/sample/)
            images.push(...collectImages(fullPath, path.join(relBase, entry.name), jobName));
        } else if (/\.(png|jpg|jpeg|webp)$/i.test(entry.name)) {
            const stat = fs.statSync(fullPath);
            const relPath = path.join(relBase, entry.name).replace(/\\/g, '/');
            images.push({
                name: entry.name,
                dir: relBase.replace(/\\/g, '/'),
                mtime: stat.mtimeMs,
                path: `/api/jobs/${jobName}/samples/${relPath}`
            });
        }
    });
    return images;
}

app.get('/api/jobs/:name/samples', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const samplesDir = path.join(jobPath, 'samples');
        const outputDir = path.join(jobPath, 'output');

        let images = [];
        images.push(...collectImages(samplesDir, 'samples', req.params.name));
        images.push(...collectImages(outputDir, 'output', req.params.name));

        images.sort((a, b) => b.mtime - a.mtime);
        res.set('Cache-Control', 'no-store');
        res.json(images);
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Serve sample image files (supports nested paths like output/sample/img.png)
app.get('/api/jobs/:name/samples/*', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const relativePath = req.params[0]; // everything after /samples/
        const filePath = path.join(jobPath, relativePath);
        if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
            res.sendFile(filePath);
        } else {
            res.status(404).json({ error: '文件不存在' });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Extract PNG Metadata helper
function extractPngMetadata(filePath) {
    try {
        const buffer = fs.readFileSync(filePath);
        let offset = 8; // skip PNG signature
        const metadata = {};

        while (offset < buffer.length) {
            const length = buffer.readUInt32BE(offset);
            const type = buffer.slice(offset + 4, offset + 8).toString('ascii');

            if (type === 'tEXt') {
                const data = buffer.slice(offset + 8, offset + 8 + length).toString('utf8');
                const nullIdx = data.indexOf('\u0000');
                if (nullIdx !== -1) {
                    const key = data.substring(0, nullIdx);
                    const val = data.substring(nullIdx + 1);
                    metadata[key] = val;
                }
            } else if (type === 'IEND') break;

            offset += 12 + length;
        }
        return metadata;
    } catch (e) {
        return null;
    }
}

// Get image metadata
app.get('/api/jobs/:name/metadata/*', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const relativePath = req.params[0];
        const filePath = path.join(jobPath, relativePath);

        if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
            const metadata = extractPngMetadata(filePath);
            res.json(metadata || {});
        } else {
            res.status(404).json({ error: '文件不存在' });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Delete a sample image
app.delete('/api/jobs/:name/samples/*', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const relativePath = req.params[0];
        const filePath = path.join(jobPath, relativePath);

        if (fs.existsSync(filePath)) {
            fs.unlinkSync(filePath);
            res.json({ success: true });
        } else {
            res.status(404).json({ error: '文件不存在' });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Job Settings Actions ---

app.post('/api/jobs/:name/open-folder', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        if (fs.existsSync(jobPath)) openNative(jobPath);
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/system/open-folder', (req, res) => {
    try {
        const { path: folderPath } = req.body;
        // On WSL the frontend sends Windows-style paths; convert for fs.existsSync
        const nativePath = toNativePath(folderPath);
        if (nativePath && fs.existsSync(nativePath)) {
            openNative(folderPath);
            res.json({ success: true });
        } else {
            res.status(404).json({ error: '文件夹不存在' });
        }
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/clear-logs', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const logsPath = path.join(jobPath, 'logs');
        if (fs.existsSync(logsPath)) {
            fs.readdirSync(logsPath).forEach(file => {
                const filePath = path.join(logsPath, file);
                try {
                    const stat = fs.statSync(filePath);
                    if (stat.isFile()) fs.unlinkSync(filePath);
                    else if (stat.isDirectory()) fs.rmSync(filePath, { recursive: true });
                } catch (e) { }
            });
        }
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.post('/api/jobs/:name/reset-config', (req, res) => {
    try {
        const jobPath = getJobPath(req.params.name);
        const { config } = getDefaultConfig();
        fs.writeFileSync(path.join(jobPath, 'config.toml'), TOML.stringify(config), 'utf8');
        const dataset = getDefaultDataset();
        fs.writeFileSync(path.join(jobPath, 'dataset.toml'), TOML.stringify(dataset), 'utf8');
        res.json({ success: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// --- Hardware Monitor ---

function getActiveGpus() {
    const active = {};
    for (const [, job] of runningJobs.entries()) {
        if (job.gpuIds) {
            job.gpuIds.split(',').forEach(id => {
                const trimmed = id.trim();
                if (trimmed) active[trimmed] = job.type === 'generation' ? 'sampling' : 'training';
            });
        }
    }
    if (persistentGenProcess && persistentGenProcess.gpuIds) {
        persistentGenProcess.gpuIds.split(',').forEach(id => {
            const trimmed = id.trim();
            if (trimmed) active[trimmed] = 'sampling';
        });
    }
    return active;
}

require('./lib/hardware').startHardwareMonitor(wss, getActiveGpus);

// Prevent server crash on unhandled errors
process.on('uncaughtException', (err) => {
    console.error('CRITICAL ERROR (Uncaught Exception):', err);
});

process.on('unhandledRejection', (reason, promise) => {
    console.error('CRITICAL ERROR (Unhandled Rejection) at:', promise, 'reason:', reason);
});

// --- Start Server ---

function checkPort(port) {
    return new Promise((resolve) => {
        const tester = net.createServer();
        tester.once('error', () => resolve(false));
        tester.once('listening', () => {
            tester.close();
            resolve(true);
        });
        tester.listen(port);
    });
}

async function findAvailablePort(startPort, maxAttempts = 10) {
    for (let port = startPort; port < startPort + maxAttempts; port++) {
        if (await checkPort(port)) return port;
    }
    return null;
}

(async () => {
    const port = await findAvailablePort(DEFAULT_PORT);

    if (!port) {
        console.error(`\nERROR: No available port found in range ${DEFAULT_PORT}-${DEFAULT_PORT + 10}`);
        process.exit(1);
    }

    if (port !== DEFAULT_PORT) {
        console.warn(`Port ${DEFAULT_PORT} was busy, using ${port} instead.`);
    }

    server.listen(port, () => {
        console.log(`Anima Training UI running at http://localhost:${port}`);
        try {
            openNative(`http://localhost:${port}`, true);
        } catch (e) {
            console.warn('Could not open browser automatically.');
        }
    });
})();


