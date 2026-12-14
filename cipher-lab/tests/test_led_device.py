"""Offline LED gate checks. Replace subprocess before importing the gate."""
import os
import subprocess
from dataclasses import dataclass, field

import pytest

_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
_OTHER = 'GPU-00000000-0000-0000-0000-000000000001'
_GPU = f'0, {_UUID}, 24000, 30\n'
_RECORD: dict[str, object] = {
    'physical_index': 0, 'uuid': _UUID, 'free_mib': 24000, 'utilization_pct': 30,
}
_PATHS = (
    r'C:\Windows\explorer.exe',
    r'C:\Windows\SystemApps\Microsoft.Windows.Search_cw5n1h2txyewy\SearchApp.exe',
    r'C:\Program Files (x86)\Microsoft\EdgeWebView\Application\158.0.4370.45\msedgewebview2.exe',
    r'F:\BaiduNetdisk\module\BrowserEngine\BaiduNetdiskUnite.exe',
    r'C:\Windows\System32\dwm.exe',
    r'C:\Windows\ImmersiveControlPanel\SystemSettings.exe',
    r'C:\Program Files\WindowsApps\OpenAI.Codex_26.1209.5187.0_x64__2p2nqsd0c76g0\app\ChatGPT.exe',
)
_QUERIES = (
    '--query-gpu=index,uuid,memory.free,utilization.gpu',
    '--query-compute-apps=gpu_uuid,pid,process_name',
)


@dataclass
class _Fake:
    gpu: str = _GPU
    apps: str = ''
    failure: tuple[int, str] | None = None
    calls: list[list[str]] = field(default_factory=list)

    def run(self, args: list[str], *, shell: bool, timeout: float, capture_output: bool,
            text: bool, check: bool) -> subprocess.CompletedProcess[str]:
        index = len(self.calls)
        self.calls.append(args)
        assert args == ['nvidia-smi', '-i', '0', _QUERIES[index], '--format=csv,noheader,nounits']
        assert not shell and 0 < timeout <= 15 and capture_output and text and check
        if self.failure == (index, 'timeout'):
            raise subprocess.TimeoutExpired(args, timeout)
        if self.failure == (index, 'exit'):
            raise subprocess.CalledProcessError(1, args, stderr='private')
        if self.failure == (index, 'missing'):
            raise FileNotFoundError('private')
        stderr = 'private' if self.failure == (index, 'warning') else ''
        return subprocess.CompletedProcess(args, 0, (self.gpu, self.apps)[index], stderr)


@pytest.fixture
def smi(monkeypatch: pytest.MonkeyPatch) -> _Fake:
    fake = _Fake()
    monkeypatch.setattr(subprocess, 'run', fake.run)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', _UUID)
    return fake


def test_import_and_boundary(smi: _Fake) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import check_led_device

    assert not smi.calls
    assert check_led_device() == _RECORD
    assert len(smi.calls) == 2


def test_wddm_desktop_self_and_other_card(smi: _Fake) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import check_led_device

    smi.gpu = f'0, {_UUID}, 32000, 0\r\n'
    smi.apps = ''.join(f'{_UUID}, {i}, {path}\r\n'
                       for i, path in enumerate((*_PATHS, _PATHS[0].upper()), os.getpid() + 1))
    smi.apps += f'{_UUID}, {os.getpid()}, python.exe\n{_OTHER}, 987, model.exe\n'
    assert check_led_device()['free_mib'] == 32000


@pytest.mark.parametrize('visible', [None, '', '0', _OTHER, _UUID + ',1', _UUID + ' '])
def test_wrong_visibility(smi: _Fake, monkeypatch: pytest.MonkeyPatch, visible: str | None) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import check_led_device

    if visible is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    with pytest.raises(RuntimeError, match='LED_DEVICE_DENIED'):
        check_led_device()
    assert not smi.calls


@pytest.mark.parametrize('row', [
    '', _GPU * 2, _GPU.replace(_UUID, _OTHER), _GPU.replace('0,', '1,', 1),
    f'0,{_UUID},23999,30', f'0,{_UUID},24000,31', f'0,{_UUID},24000,-1',
    f'0,{_UUID},[N/A],0', f'0,{_UUID},24000,N/A', f'0,{_UUID},24_000,0', 'bad',
])
def test_invalid_snapshot(smi: _Fake, row: str) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import check_led_device

    smi.gpu = row
    with pytest.raises(RuntimeError, match='LED_DEVICE_DENIED'):
        check_led_device()
    assert len(smi.calls) == 1


@pytest.mark.parametrize('row', [
    'bad', '\n', '[N/A],42,dwm.exe', f'{_UUID},0,dwm.exe', f'{_UUID},N/A,dwm.exe',
    f'{_UUID},42,', f'{_UUID},42,[N/A]', f'{_UUID},42,unknown.exe', f'{_UUID},42,python.exe',
    f'{_UUID},42,Qwen.exe', f'{_UUID},42,notexplorer.exe', f'{_UUID},42,model.exe,dwm.exe',
])
def test_uncertain_or_busy(smi: _Fake, row: str) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import check_led_device

    row = row.replace(',42,', f',{os.getpid() + 1},')
    smi.apps = f'{_UUID},{os.getpid() + 100},{_PATHS[4]}\n{row}'
    with pytest.raises(RuntimeError, match='^LED_DEVICE_DENIED$'):
        check_led_device()


@pytest.mark.parametrize('path', [
    'explorer.exe', r'C:\Temp\dwm.exe', r'C:\Windows\System32\explorer.exe',
    r'C:\Windows\System32\..\explorer.exe', _PATHS[2].replace('158.0.4370.45', 'unknown'),
    _PATHS[3].replace('F:', 'D:'), _PATHS[6].replace('2p2nqsd0c76g0', 'other'),
])
def test_untrusted_path(smi: _Fake, path: str) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import check_led_device

    smi.apps = f'{_UUID},{os.getpid() + 1},{path}\n'
    with pytest.raises(RuntimeError, match='^LED_DEVICE_DENIED$'):
        check_led_device()


def test_validate_offline(smi: _Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import validate_record

    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    validate_record(_RECORD)
    validate_record({**_RECORD, 'free_mib': 32000, 'utilization_pct': 0})
    assert not smi.calls


@pytest.mark.parametrize('record', [
    None, [], {}, {'uuid': _UUID}, {**_RECORD, 'pid': 123},
    *({**_RECORD, 'physical_index': value} for value in (False, 0.0, 1, '0')),
    *({**_RECORD, 'uuid': value} for value in (_OTHER, None, _UUID.lower())),
    *({**_RECORD, 'free_mib': value} for value in (23999, 24000.0, '24000', None)),
    *({**_RECORD, 'utilization_pct': value} for value in (-1, 31, True, 0.0, '0')),
])
def test_invalid_record(smi: _Fake, record: object) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import validate_record

    with pytest.raises(ValueError, match='^INVALID_LED_DEVICE_RECORD$'):
        validate_record(record)
    assert not smi.calls


@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('kind', ['timeout', 'exit', 'missing', 'warning'])
def test_query_failure(smi: _Fake, index: int, kind: str) -> None:
    from cipher_lab_plugins.arx_pairs.led_device import check_led_device

    smi.failure = index, kind
    with pytest.raises(RuntimeError, match='^LED_DEVICE_DENIED$'):
        check_led_device()
    assert len(smi.calls) == index + 1
