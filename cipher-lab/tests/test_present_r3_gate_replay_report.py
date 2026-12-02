from __future__ import annotations

import json
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree

from cipher_lab_plugins.direct_block.present_r3_gate_replay.report import report_files

_PARENT = '6ed8a8d3e283ea2765400ccf5c6a294df0bc125f'
_SOURCE_FILE = 'cipher_lab_plugins/direct_block/present_r3_gate_replay/report.py'
_NS = {'svg': 'http://www.w3.org/2000/svg'}


def _probe(step: int, rows: int, *, offset: float = 0.) -> dict[str, object]:
    def gate(mean: float) -> dict[str, float]:
        return {'mean': mean, 'std': .021, 'fraction_le_0_1': .003, 'fraction_ge_0_9': .004}

    return {
        'step': step, 'rows': rows, 'input_sha256': 'b' * 64,
        'gates': {
            'layers': [
                {'i': gate(.99), 'f': gate(.98), 'g': gate(-.97), 'o': gate(.96)},
                {'i': gate(.3125 + offset), 'f': gate(.94), 'g': gate(-.93),
                 'o': gate(.6875 - offset)},
            ],
            'native_max_abs_error': {'output': 1e-7, 'hidden': 2e-7, 'cell': 3e-7},
        },
        'hidden_std_rms': .021,
        'native_hidden_grad_rms': .000125 + offset,
        'grad_rms': [.111, .222, .333, .444],
        'groups': [
            {'weight_rms': .125 * (g + 1) + offset, 'weight_grad_rms': .002,
             'hidden_grad_contribution_rms': .003, 'label_hidden_cov_rms': .004}
            for g in range(4)
        ],
    }


def _window(epoch: int, rows: int = 10) -> dict[str, object]:
    return {'epoch': epoch, 'rows': rows, 'groups': [
        {'bce': .625 + g / 32, 'accuracy': .5, 'correct_bits': 80, 'bits': 160}
        for g in range(4)
    ]}


def _saved(arms: dict[str, object], *, status: str = 'SUCCEEDED') -> dict[str, object]:
    run_id = 'fake-gate-replay'
    return {
        'run_id': run_id, 'run_ref': f'data/{run_id}/run.json', 'run_sha256': 'a' * 64,
        'source': {_SOURCE_FILE: 'c' * 64}, 'status': status,
        'counts': {'attempted_optimizer_updates': 13, 'completed_optimizer_updates': 12,
                   'attempted_forward_rows': 43, 'completed_forward_rows': 40,
                   'completed_null_words': 0},
        'recipe': {'parent_release': _PARENT, 'parent_run_id': 'fake-frozen-parent',
                   'window_rows': 10, 'batch_size': 4, 'epochs': 2},
        'summary': {'arms': arms, 'test': {'secret_fixture_only': .987654321}},
    }


def _figure(html: str, name: str) -> ElementTree.Element:
    for chunk in html.split('<svg ')[1:]:
        if f'id="{name}"' in chunk.split('>', 1)[0]:
            return ElementTree.fromstring(f'<svg {chunk.split("</svg>", 1)[0]}</svg>')
    raise AssertionError(f'missing SVG {name}')


def _points(figure: ElementTree.Element, panel: str, arm: str, series: str) -> dict[int, float]:
    return {int(mark.attrib['data-step']): float(mark.attrib['data-value'])
            for mark in figure.findall(f".//svg:g[@data-panel='{panel}']/svg:circle", _NS)
            if mark.attrib['data-arm'] == arm and mark.attrib['data-series'] == series}


class GateReplayReportTests(TestCase):
    def test_complete_report_uses_the_saved_schema_and_runstore_provenance(self) -> None:
        saved = _saved({
            'k01-s73': {'train': [{'epoch': 1, 'step': 3, 'train_bce': .671875},
                                  {'epoch': 2, 'step': 6, 'train_bce': .65625}],
                        'group_train': [_window(1), _window(2)],
                        'trace': [_probe(5, 2), _probe(0, 4), _probe(3, 4)],
                        'epochs_completed': 2, 'best_reloaded': True},
            'k01-s71': {'train': [{'epoch': 1, 'step': 3, 'train_bce': .59375}],
                        'group_train': [_window(1)], 'trace': [_probe(3, 4, offset=.0625)]},
        })
        before = json.dumps(saved, sort_keys=True)
        with (patch('builtins.open', side_effect=AssertionError('unexpected I/O')),
              patch('io.open', side_effect=AssertionError('unexpected I/O'))):
            files = report_files(saved)
        self.assertEqual(json.dumps(saved, sort_keys=True), before)
        self.assertEqual(files, report_files(saved))
        self.assertEqual(set(files), {'report.md', 'index.html', 'source.json'})
        self.assertTrue(all(type(value) is bytes for value in files.values()))
        self.assertEqual(json.loads(files['source.json']), {
            'schema': 1, 'run_id': saved['run_id'], 'run_ref': saved['run_ref'],
            'run_sha256': saved['run_sha256'],
        })
        md, html = (files[name].decode() for name in ('report.md', 'index.html'))
        for document in (md, html):
            for value in (_PARENT, 'fake-frozen-parent', _SOURCE_FILE, 'a' * 64, 'c' * 64,
                          'SUCCEEDED', '0.671875', '0.3125', '0.6875', '0.000125', '3e-07'):
                self.assertIn(value, document)
            for value in ('secret_fixture_only', '0.987654321', 'TEST'):
                self.assertNotIn(value, document)
        self.assertIn('| 前向行 | 43 | 40 |', md)
        self.assertIn('| 优化器更新 | 13 | 12 |', md)
        self.assertIn('| 空标签 | — | 0 |', md)
        self.assertIn('| k01-s73 | 3 | 10 |', md)
        self.assertIn('(index.html#method-flow)', md)
        self.assertIn('(index.html#step-aligned)', md)
        self.assertIn('原生', ''.join(_figure(html, 'method-flow').itertext()))

        figure = _figure(html, 'step-aligned')
        for gate, gate_mean in (('i', .3125), ('o', .6875)):
            self.assertEqual(_points(figure, 'layer1-gates', 'k01-s73', gate),
                             dict.fromkeys((0, 3, 5), gate_mean))
        self.assertEqual(_points(figure, 'layer1-gates', 'k01-s71', 'i'), {3: .375})
        self.assertEqual(_points(figure, 'native-hidden-grad', 'k01-s73', 'rms'),
                         {0: .000125, 3: .000125, 5: .000125})
        for group in range(4):
            self.assertEqual(_points(figure, 'head-weight', 'k01-s73', f'mod{group}'),
                             dict.fromkeys((0, 3, 5), .125 * (group + 1)))
            self.assertEqual(_points(figure, 'train-group-bce', 'k01-s73', f'mod{group}'),
                             dict.fromkeys((3, 6), .625 + group / 32))
        xs: dict[int, set[float]] = {}
        for mark in figure.findall('.//svg:circle[@data-step]', _NS):
            xs.setdefault(int(mark.attrib['data-step']), set()).add(float(mark.attrib['cx']))
        self.assertEqual(set(xs), {0, 3, 5, 6})
        self.assertTrue(all(len(positions) == 1 for positions in xs.values()))
        centers = {step: next(iter(positions)) for step, positions in xs.items()}
        self.assertAlmostEqual((centers[3] - centers[0]) * 2, centers[6] - centers[0])
        self.assertAlmostEqual((centers[6] - centers[5]) * 6, centers[6] - centers[0], places=2)
        self.assertFalse(figure.findall('.//svg:polyline', _NS))

    def test_partial_keeps_saved_points_and_never_treats_a_window_index_as_a_step(self) -> None:
        probe = {'step': 0, 'rows': 4, 'native_hidden_grad_rms': 0., 'groups': [{}]}
        saved = _saved({'k01-s73': {'trace': [probe, {'step': 4, 'rows': 4}],
                                   'group_train': [_window(1), _window(2, rows=2)]}},
                       status='STOPPED')
        files = report_files(saved)
        figure = _figure(files['index.html'].decode(), 'step-aligned')
        self.assertEqual(_points(figure, 'native-hidden-grad', 'k01-s73', 'rms'), {0: 0.})
        self.assertEqual(_points(figure, 'layer1-gates', 'k01-s73', 'i'), {})
        self.assertEqual(_points(figure, 'train-group-bce', 'k01-s73', 'mod0'), {3: .625})
        md = files['report.md'].decode()
        self.assertIn('STOPPED', md)
        self.assertIn('| 2 | — | 2 |', md)
        self.assertIn('| k01-s73 | 2 | 8 |', md)
        files = report_files({**saved, 'recipe': {}})
        figure = _figure(files['index.html'].decode(), 'step-aligned')
        self.assertEqual(_points(figure, 'train-group-bce', 'k01-s73', 'mod0'), {})
        self.assertIn('| 1 | — | 10 |', files['report.md'].decode())

    def test_short_batch_gradient_is_identified_at_the_saved_step_with_raw_values(self) -> None:
        slot = 'k01-s73'
        saved = _saved({slot: {'trace': [
            {'step': 0, 'rows': 4, 'native_hidden_grad_rms': .003},
            {'step': 2, 'rows': 2, 'native_hidden_grad_rms': .009},
            {'step': 3, 'native_hidden_grad_rms': .005},
        ]}}, status='STOPPED')
        files = report_files(saved)
        md, html = (files[name].decode() for name in ('report.md', 'index.html'))
        figure = _figure(html, 'step-aligned')
        self.assertEqual(_points(figure, 'native-hidden-grad', slot, 'rms'),
                         {0: .003, 2: .009, 3: .005})
        short_marks = figure.findall('.//svg:circle[@data-short-batch]', _NS)
        self.assertEqual(len(short_marks), 1)
        self.assertEqual(short_marks[0].attrib['data-step'], '2')
        self.assertIn('短批 2 / 4 行', ''.join(short_marks[0].itertext()))
        rings = figure.findall(".//svg:g[@aria-hidden='true']/svg:circle", _NS)
        self.assertEqual(len(rings), 1)
        for axis in ('cx', 'cy'):
            self.assertEqual(rings[0].attrib[axis], short_marks[0].attrib[axis])
        self.assertIn('外环标示短批', ''.join(figure.itertext()))
        for document in (md, html):
            self.assertIn('原生隐藏梯度和分组隐藏梯度贡献均基于均值 BCE', document)
            self.assertIn('满批行数 / 短批行数', document)
            self.assertIn('保留保存的原始值', document)
            self.assertIn('满批与短批之间的变化本身不足以说明训练动态改变', document)
        self.assertIn('| 2 | 2 | — | — | 0.009 |', md)

        partial_html = report_files({**saved, 'recipe': {}})['index.html'].decode()
        partial = _figure(partial_html, 'step-aligned')
        self.assertEqual(_points(partial, 'native-hidden-grad', slot, 'rms'),
                         {0: .003, 2: .009, 3: .005})
        self.assertFalse(partial.findall('.//svg:circle[@data-short-batch]', _NS))

    def test_planned_and_preflight_counts_are_separate_from_durable_observations(self) -> None:
        saved = _saved({'k01-s73': {'epochs_completed': 0, 'best_reloaded': False,
                                   'trace': [], 'group_train': []}}, status='STOPPED')
        recipe, summary = saved['recipe'], saved['summary']
        assert isinstance(recipe, dict) and isinstance(summary, dict)
        recipe.update(probe_batches=4, probe_rows=14, updates_per_fit=6)
        summary['preflight'] = {'status': 'PASSED', 'attempted_forward_rows': 16,
                                'completed_forward_rows': 16, 'completed_optimizer_updates': 2}
        md = report_files(saved)['report.md'].decode()
        self.assertIn('| k01-s73 | 0 | 0 |', md)
        self.assertIn('| 每臂计划探针批次 | 4 |', md)
        self.assertIn('| 每臂计划探针行 | 14 |', md)
        self.assertIn('| 人工门禁前向行 | 16 | 16 |', md)
        self.assertIn('| 人工门禁优化器更新 | — | 2 |', md)
        self.assertIn('| k01-s73 | 0 | 否 |', md)

    def test_snapshot_before_any_arm_renders_without_inventing_counts(self) -> None:
        saved = _saved({}, status='RUNNING')
        files = report_files({**saved, 'summary': {}, 'recipe': {}, 'counts': {}})
        md, html = (files[name].decode() for name in ('report.md', 'index.html'))
        for document in (md, html):
            self.assertIn('RUNNING', document)
            self.assertIn('未保存训练臂记录', document)
            self.assertIn('未保存可绘制的观测', document)
        self.assertIn('| 优化器更新 | — | — |', md)
        self.assertFalse(_figure(html, 'step-aligned').findall('.//svg:circle[@data-step]', _NS))
