"""Read-only, per-launch resource gate for cross_rep on physical GPU 0."""
import csv
import os
import re
import subprocess

_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
# Pin verified full desktop and remote-control executable paths (no aliases).
_DESKTOP = frozenset(path.lower() for path in (
    r'C:\Windows\explorer.exe',
    r'C:\Windows\SystemApps\Microsoft.Windows.Search_cw5n1h2txyewy\SearchApp.exe',
    r'C:\Program Files (x86)\Microsoft\EdgeWebView\Application\158.0.4370.45\msedgewebview2.exe',
    r'F:\BaiduNetdisk\module\BrowserEngine\BaiduNetdiskUnite.exe',
    r'C:\Windows\System32\dwm.exe',
    r'C:\Windows\ImmersiveControlPanel\SystemSettings.exe',
    r'C:\Program Files\WindowsApps\OpenAI.Codex_26.1209.5187.0_x64__2p2nqsd0c76g0\app\ChatGPT.exe',
    r'C:\Windows\SystemApps\ShellExperienceHost_cw5n1h2txyewy\ShellExperienceHost.exe',
    r'C:\Program Files\WindowsApps\Microsoft.YourPhone_1.25072.81.0_x64__8wekyb3d8bbwe'
    r'\PhoneExperienceHost.exe',
    r'F:\uuRemote\GameViewer\bin\GameViewerServer.exe',
    r'C:\Users\1304Lijinlin\AppData\Local\Kingsoft\WPS Office\12.1.0.30321'
    r'\office6\promecefpluginhost.exe',
))


def _query(fields: str) -> list[list[str]]:
    result = subprocess.run(
        ['nvidia-smi', '-i', '0', fields, '--format=csv,noheader,nounits'],
        shell=False, timeout=10, capture_output=True, text=True, check=True,
    )
    if result.returncode or result.stderr:
        raise ValueError
    return [next(csv.reader([line], skipinitialspace=True, strict=True))
            for line in result.stdout.splitlines()]


def _decimal(value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError
    return int(value)


def _check_processes() -> None:
    # WDDM does not reliably expose per-process memory. Never infer idle from N/A.
    own_pid = os.getpid()
    for uuid, pid_text, name in _query('--query-compute-apps=gpu_uuid,pid,process_name'):
        if not re.fullmatch(r'GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}',
                            uuid, re.ASCII):
            raise ValueError
        if uuid.lower() != _UUID.lower():
            continue
        pid = _decimal(pid_text)
        if not 0 < pid <= 0xFFFFFFFF:
            raise ValueError
        if pid != own_pid and (not name.isascii() or name.lower() not in _DESKTOP):
            raise ValueError


def validate_record(record: object) -> None:
    """Validate saved evidence only; this does not replace a fresh device check."""
    if (type(record) is not dict
            or record.keys() != {'physical_index', 'uuid', 'free_mib', 'utilization_pct'}
            or type(record['physical_index']) is not int or record['physical_index'] != 0
            or type(record['uuid']) is not str or record['uuid'] != _UUID
            or type(record['free_mib']) is not int or record['free_mib'] < 24000
            or type(record['utilization_pct']) is not int
            or not 0 <= record['utilization_pct'] <= 30):
        raise ValueError('INVALID_CROSS_REP_DEVICE_RECORD')


def check_device() -> dict[str, object]:
    """Return only aggregate evidence or refuse without exposing raw diagnostics."""
    try:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != _UUID:
            raise ValueError
        (row,) = _query('--query-gpu=index,uuid,memory.free,utilization.gpu')
        index, uuid, memory, utilization = row
        if index != '0':
            raise ValueError
        record: dict[str, object] = {
            'physical_index': 0, 'uuid': uuid, 'free_mib': _decimal(memory),
            'utilization_pct': _decimal(utilization),
        }
        validate_record(record)
        _check_processes()
        return record
    except Exception:
        raise RuntimeError('CROSS_REP_DEVICE_DENIED') from None
