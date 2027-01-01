"""Read-only, per-launch resource gate for cross_rep on authorized physical GPUs."""
import csv
import os
import re
import subprocess

_ALLOWED_GPUS: dict[int, str] = {
    0: 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
    1: 'GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5',
}
_UUID_TO_INDEX: dict[str, int] = {uuid: idx for idx, uuid in _ALLOWED_GPUS.items()}
_SYSTEM_KERNEL_PID = 4
_INSUFFICIENT_PERMISSIONS = '[Insufficient Permissions]'
# Pin verified full desktop and remote-control executable paths (no aliases).
_DESKTOP = frozenset(path.lower() for path in (
    r'C:\Windows\explorer.exe',
    r'C:\Windows\SystemApps\Microsoft.Windows.Search_cw5n1h2txyewy\SearchApp.exe',
    r'C:\Program Files (x86)\Microsoft\EdgeWebView\Application\158.0.4370.45\msedgewebview2.exe',
    r'F:\BaiduNetdisk\module\BrowserEngine\BaiduNetdiskUnite.exe',
    r'C:\Windows\System32\dwm.exe',
    r'C:\Windows\System32\LogonUI.exe',
    r'C:\Windows\ImmersiveControlPanel\SystemSettings.exe',
    r'C:\Program Files\WindowsApps\OpenAI.Codex_26.1209.5187.0_x64__2p2nqsd0c76g0\app\ChatGPT.exe',
    r'C:\Windows\SystemApps\ShellExperienceHost_cw5n1h2txyewy\ShellExperienceHost.exe',
    r'C:\Windows\SystemApps\Microsoft.LockApp_cw5n1h2txyewy\LockApp.exe',
    r'C:\Windows\SystemApps\MicrosoftWindows.Client.CBS_cw5n1h2txyewy\TextInputHost.exe',
    r'C:\Program Files\WindowsApps\Microsoft.YourPhone_1.25072.81.0_x64__8wekyb3d8bbwe'
    r'\PhoneExperienceHost.exe',
    r'F:\uuRemote\GameViewer\bin\GameViewerServer.exe',
    r'C:\Users\1304Lijinlin\AppData\Local\Kingsoft\WPS Office\12.1.0.30321'
    r'\office6\promecefpluginhost.exe',
))
_AUTHORIZED_STANDING_PYTHON = r'c:\python313\python.exe'
_AUTHORIZED_GPU1_STRATA = (
    r'c:\users\1304lijinlin\appdata\local\strata\components\shapes\q4_lite'
    r'\engine\0.1.79-windows-x86_64-cuda-cuda13\strata-q4-lite.exe'
)
_MIN_FREE_MIB: dict[int, int] = {0: 24000, 1: 10000}


def _query(physical_index: int, fields: str) -> list[list[str]]:
    result = subprocess.run(
        ['nvidia-smi', '-i', str(physical_index), fields, '--format=csv,noheader,nounits'],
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


def _authorized_standing_pid(physical_index: int) -> tuple[int, str] | None:
    if physical_index == 0:
        raw = os.environ.get('CROSS_REP_ALLOW_STANDING_PID', '').strip()
        expected_path = _AUTHORIZED_STANDING_PYTHON
    elif physical_index == 1:
        raw = os.environ.get('CROSS_REP_ALLOW_GPU1_STRATA_PID', '').strip()
        expected_path = _AUTHORIZED_GPU1_STRATA
    else:
        return None
    if not raw:
        return None
    pid = _decimal(raw)
    if not 0 < pid <= 0xFFFFFFFF:
        raise ValueError
    return pid, expected_path


def _check_processes(physical_index: int, expected_uuid: str) -> None:
    # WDDM does not reliably expose per-process memory. Never infer idle from N/A.
    own_pid = os.getpid()
    standing = _authorized_standing_pid(physical_index)
    for uuid, pid_text, name in _query(
        physical_index, '--query-compute-apps=gpu_uuid,pid,process_name',
    ):
        if not re.fullmatch(r'GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}',
                            uuid, re.ASCII):
            raise ValueError
        if uuid.lower() != expected_uuid.lower():
            continue
        pid = _decimal(pid_text)
        if not 0 < pid <= 0xFFFFFFFF:
            raise ValueError
        if pid == own_pid:
            continue
        if pid == _SYSTEM_KERNEL_PID and name == _INSUFFICIENT_PERMISSIONS:
            continue
        if (standing is not None and pid == standing[0]
                and name.isascii() and name.lower() == standing[1]):
            continue
        if not name.isascii() or name.lower() not in _DESKTOP:
            raise ValueError


def validate_record(record: object) -> None:
    """Validate saved evidence only; this does not replace a fresh device check."""
    if (type(record) is not dict
            or record.keys() != {'physical_index', 'uuid', 'free_mib', 'utilization_pct'}
            or type(record['physical_index']) is not int
            or record['physical_index'] not in _ALLOWED_GPUS
            or type(record['uuid']) is not str
            or record['uuid'] != _ALLOWED_GPUS[record['physical_index']]
            or type(record['free_mib']) is not int
            or record['free_mib'] < _MIN_FREE_MIB[record['physical_index']]
            or type(record['utilization_pct']) is not int
            or not 0 <= record['utilization_pct'] <= 30):
        raise ValueError('INVALID_CROSS_REP_DEVICE_RECORD')


def check_device() -> dict[str, object]:
    """Return only aggregate evidence or refuse without exposing raw diagnostics."""
    try:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible not in _UUID_TO_INDEX:
            raise ValueError
        physical_index = _UUID_TO_INDEX[visible]
        (row,) = _query(physical_index, '--query-gpu=index,uuid,memory.free,utilization.gpu')
        index, uuid, memory, utilization = row
        if index != str(physical_index):
            raise ValueError
        record: dict[str, object] = {
            'physical_index': physical_index, 'uuid': uuid, 'free_mib': _decimal(memory),
            'utilization_pct': _decimal(utilization),
        }
        validate_record(record)
        _check_processes(physical_index, visible)
        return record
    except Exception:
        raise RuntimeError('CROSS_REP_DEVICE_DENIED') from None
