const { execFileSync, execSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const ROOT_DIR = path.join(__dirname, '..', '..');

function execWindowsPowerShellSync(script, options = {}) {
    return execFileSync('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', script], {
        ...options,
        stdio: options.stdio ?? 'pipe',
        windowsHide: options.windowsHide ?? true
    });
}

function getPythonCmd() {
    const venvPath = path.join(ROOT_DIR, 'venv');
    if (process.platform === 'win32') {
        const p = path.join(venvPath, 'Scripts', 'python.exe');
        return fs.existsSync(p) ? p : 'python';
    } else {
        const p = path.join(venvPath, 'bin', 'python');
        return fs.existsSync(p) ? p : 'python3';
    }
}

function canImport(pythonCmd, moduleName) {
    try {
        if (process.platform === 'win32') {
            execWindowsPowerShellSync(`& "${pythonCmd}" -c 'import ${moduleName}'`, { stdio: 'pipe' });
        } else {
            execSync(`"${pythonCmd}" -c "import ${moduleName}"`, { stdio: 'pipe' });
        }
        return true;
    } catch {
        return false;
    }
}

function pipInstall(pythonCmd, pkgPath) {
    if (process.platform === 'win32') {
        execWindowsPowerShellSync(`& "${pythonCmd}" -m pip install --no-deps -e "${pkgPath}"`, { stdio: 'pipe' });
    } else {
        execSync(`"${pythonCmd}" -m pip install --no-deps -e '${pkgPath}'`, { stdio: 'pipe' });
    }
}

function ensurePackage(pkgPath, moduleName, { label, unavailableMsg, fixHint }) {
    if (!fs.existsSync(pkgPath)) return;
    const pythonCmd = getPythonCmd();
    if (canImport(pythonCmd, moduleName)) {
        console.log(`[setup] ${label} verified.`);
        return;
    }
    console.log(`[setup] Installing ${label}...`);
    try {
        pipInstall(pythonCmd, pkgPath);
        console.log(`[setup] ${label} installed.\n`);
    } catch {
        console.warn(`[setup] Could not install ${label}. ${unavailableMsg}`);
        if (fixHint) console.warn(`[setup] To fix manually, run: ${fixHint}\n`);
    }
}

function ensureCudaDirectBackend() {
    if (process.platform !== 'win32') return;
    ensurePackage(
        path.join(ROOT_DIR, 'cuda_direct_pkg'),
        'cuda_direct_backend',
        {
            label: 'cuda_direct_backend',
            unavailableMsg: 'Multi-GPU cuda_direct will be unavailable.',
            fixHint: null,
        }
    );
}

function ensureWdParallel() {
    const pkgPath = path.join(ROOT_DIR, 'wd_parallel_pkg');
    ensurePackage(
        pkgPath,
        'wd_parallel',
        {
            label: 'wd_parallel',
            unavailableMsg: 'TP/SP training may be unavailable.',
            fixHint: `pip install -e "${pkgPath}"`,
        }
    );
}

function runSetup() {
    // XPU-cleanup BEGIN (2026-11-22): cuda_direct_backend 已从本机移除。
    // 它是 Windows 多卡 CUDA-direct 传输特性（要求 torch.cuda.device_count() > 1），
    // 本机无 CUDA 永不触发；且其开机 import 校验恒失败 → 每次启动都重跑 pip install -e（约 30s 延迟）。
    // 若将来需要多卡 CUDA，连同 cuda_direct_pkg/ 一起恢复（git/备份找回后取消下面这行注释）：
    // ensureCudaDirectBackend();
    ensureWdParallel();
}

module.exports = { runSetup };
