"""Read-only host inventory. Does not open serial ports/cameras or authorize motion."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path


def command(argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=15)
        return {'exit_code': result.returncode, 'stdout': result.stdout.strip(),
                'stderr': result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'unavailable': str(error)}


def inventory(storage, probe_torch=False):
    storage = Path(storage).resolve(strict=True)
    disk = shutil.disk_usage(storage)
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'lerobot', 'numpy',
                 'pillow', 'opencv-python', 'opencv-python-headless', 'safetensors'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    report = dict(kind='read_only_environment_inventory', motion_authorized=False,
                  hostname=platform.node(), platform=platform.platform(),
                  architecture=platform.machine(), python=platform.python_version(),
                  storage=str(storage), disk_free_bytes=disk.free,
                  disk_total_bytes=disk.total, packages=packages)
    l4t = Path('/etc/nv_tegra_release')
    report['l4t_release'] = l4t.read_text().strip() if l4t.is_file() else None
    report['gpu'] = command(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                             '--format=csv,noheader'])
    report['serial_by_id'] = sorted(str(p) for p in Path('/dev/serial/by-id').glob('*'))
    report['camera_by_id'] = sorted(str(p) for p in Path('/dev/v4l/by-id').glob('*'))
    report['video_devices'] = sorted(str(p) for p in Path('/dev').glob('video*'))
    if probe_torch:
        # Query capability only: no model, tensor allocation or motor connection.
        report['torch_probe'] = command([__import__('sys').executable, '-c',
            "import torch,json; ok=torch.cuda.is_available(); "
            "print(json.dumps(dict(version=torch.__version__,cuda_build=torch.version.cuda,"
            "cuda_available=ok,device=torch.cuda.get_device_name(0) if ok else None,"
            "capability=torch.cuda.get_device_capability(0) if ok else None)))"])
    report['limits'] = [
        'Device discovery does not verify camera identity, sensor timestamps or calibration.',
        'No serial/camera device was opened; torque and motor setup remain unverified.',
        'This inventory is not a Thor inference test or a real-motion validation report.',
        'Measure disk use on real camera recordings before estimating two-hour storage.']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', required=True, help='Existing recording destination')
    parser.add_argument('--output', required=True)
    parser.add_argument('--probe-torch', action='store_true')
    args = parser.parse_args()
    report = inventory(args.storage, args.probe_torch)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
