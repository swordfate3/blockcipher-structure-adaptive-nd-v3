from __future__ import annotations

import json
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree

from cipher_lab_plugins.direct_block.present_r3_scale_5m.report import report_files

_BATCH = 'innovation2-present80-r3-scale-5m-20261202'
_PARENT = 'innovation2-present80-r3-group-diagnostic-20261202'
_NS = {'svg': 'http://www.w3.org/2000/svg'}


def _window(index: int, *bces: float) -> dict[str, object]:
    return {'epoch': index, 'rows': 524288, 'groups': [
        {'bce': bce, 'accuracy': .625, 'correct_bits': 30, 'bits': 48} for bce in bces
    ]}


def _saved(arm: dict[str, object] | None = None, *, seed: int = 73,
           status: str = 'SUCCEEDED', updates: int | None = None,
           **summary: object) -> dict[str, object]:
    run_id = f'{_BATCH}-s{seed}'
    slot = f'k01-s{seed}'
    counts = {'completed_forward_rows': 52494336}
    if updates is not None:
        counts.update(attempted_optimizer_updates=updates + (status == 'STOPPED'),
                      completed_optimizer_updates=updates)
    return {'run_id': run_id, 'run_ref': f'data/{run_id}/run.json', 'run_sha256': 'a' * 64,
            'status': status, 'counts': counts,
            'recipe': {'method': 'direct-block-present80-r3-scale-5m-v1',
                       'parent_run_id': _PARENT, 'arms': {slot: {'init_seed': seed}},
                       'batch_size': 250, 'window_rows': 524288, 'epochs': 100,
                       'train_rows': 5000000, 'test_rows': 65536, 'order_seed': 20261201,
                       'complete_passes': 10, 'partial_pass_rows': 2428800},
            'summary': {'arms': {} if arm is None else {slot: {'init_seed': seed, **arm}},
                        **summary}}


def _svg(html: str, name: str) -> ElementTree.Element:
    for chunk in html.split('<svg ')[1:]:
        if f'id="{name}"' in chunk.split('>', 1)[0]:
            return ElementTree.fromstring(f'<svg {chunk.split("</svg>", 1)[0]}</svg>')
    raise AssertionError(f'missing SVG {name}')


class ScaleReportTests(TestCase):
    def test_saved_scores_coverage_and_provenance(self) -> None:
        arm = {'key_id': 'K01', 'key_verification': 'PASSED', 'epochs_completed': 100,
               'best_reloaded': True, 'selected': {'epoch': 100, 'step': 209800,
                                                 'ref': 'model/k01-s73.pt', 'sha256': 'b' * 64},
               'wiring_sha': 'c' * 64, 'train_label_sha256': 'd' * 64,
               'test_label_sha256': 'e' * 64, 'train_panel_sha256': 'f' * 64,
               'test_panel_sha256': '0' * 64}
        score = {'rows': 16, 'bce': .1234, 'accuracy': .75, 'correct_bits': 768,
                 'total_bits': 1024, 'block_accuracy': .25, 'correct_blocks': 4,
                 'groups': {'mod3': {'accuracy': .875}}}
        saved = _saved(arm, updates=209800, phase='COMPLETE', public_kat='PASSED',
                       test={'model': score, 'constant': {'rows': 16, 'bce': .69876}},
                       panel={'sha256': '1' * 64, 'train_sha256': '2' * 64,
                              'test_sha256': '3' * 64, 'prefix_sha256': '4' * 64,
                              'prefix_rows': 524288, 'train_rows': 5000000, 'test_rows': 65536,
                              'encoding': 'little-endian uint64', 'unique': True})
        counts = saved['counts']
        assert isinstance(counts, dict)
        counts.update(completed_real_blocks=5065552, completed_null_words=0)
        before = json.dumps(saved, sort_keys=True)
        with (
            patch('builtins.open', side_effect=AssertionError('unexpected report I/O')),
            patch('io.open', side_effect=AssertionError('unexpected report I/O')),
        ):
            files = report_files(saved)
        self.assertEqual(json.dumps(saved, sort_keys=True), before)
        self.assertEqual(files, report_files(saved))
        self.assertEqual(set(files), {'report.md', 'index.html', 'source.json'})
        self.assertTrue(all(type(value) is bytes for value in files.values()))
        self.assertEqual(json.loads(files['source.json']), {
            'schema': 1, 'run_id': saved['run_id'], 'run_ref': saved['run_ref'],
            'run_sha256': 'a' * 64,
        })
        md, html = (files[name].decode() for name in ('report.md', 'index.html'))
        self.assertIn('(index.html#method-flow)', md)
        flow = _svg(html, 'method-flow')
        self.assertIn('按更新数记录四组 TRAIN 指标', ''.join(flow.itertext()))
        self.assertIn('回读末权重后评估 TEST', ''.join(flow.itertext()))
        for document in (md, html):
            for value in ('52,428,800', '52,494,336', '209,800', '5,000,000', '2,428,800',
                          '524,288', '65,536', '20,261,201', '0.1234', '0.69876', '87.5000%',
                          '768/1,024', '4/16', '25.0000%', 'model/k01-s73.pt',
                          'little-endian uint64', 'PASSED', 'SUCCEEDED'):
                self.assertIn(value, document)
            for digit in 'abcdef01234':
                self.assertIn(digit * 64, document)
        self.assertIn('| 已完成记录窗口 | 100 |', md)
        self.assertIn('| 实际完整遍历 | 10 |', md)
        self.assertIn('| 实际余段行数 | 2,428,800 |', md)
        self.assertIn('| TRAIN 常数 | 16 | 0.69876 | — | — | — | —/16 |', md)
        self.assertIn('| 标签及公开 KAT 块 | — | 5,065,552 |', md)
        self.assertIn('| 空标签 | — | 0 |', md)

    def test_group_onset_and_plots_use_recording_windows_and_update_steps(self) -> None:
        arm = {'epochs_completed': 8,
               'train': [{'epoch': 2, 'step': 4196, 'train_bce': .685},
                         {'epoch': 3, 'step': 6294, 'train_bce': .61},
                         {'epoch': 8, 'step': 16784, 'train_bce': .59}],
               'group_train': [_window(8, .58, .60, .62, .64),
                               _window(2, .65, .63, .70, .70),
                               _window(3, .64, .62, .66, .68),
                               _window(4, .63, .66, .61, .67),
                               _window(6, .61, .61, .60, .65),
                               _window(6, .60, .61, .59, .64)]}
        files = report_files(_saved(arm, updates=16784, status='STOPPED'))
        md, html = (files[name].decode() for name in ('report.md', 'index.html'))
        self.assertIn('| 余 0 | 3 | 6,294 |', md)  # equality at window 2 does not qualify
        self.assertIn('| 余 1 | 2 | 4,196 |', md)
        self.assertIn('| 余 2 | 未见达标 | — |', md)  # duplicate and missing windows break streaks
        self.assertIn('| 4 | 8,392 | 524,288 | — |', md)
        self.assertNotIn('训练轮次（epoch）', html)
        for name in ('group-bce', 'group-accuracy'):
            plot = _svg(html, name)
            self.assertIn('累计优化器更新步', ''.join(plot.itertext()))
            self.assertIn('209,800', ''.join(plot.itertext()))
            for group in range(4):
                series = plot.find(f"svg:g[@data-group='{group}']", _NS)
                assert series is not None
                circles = series.findall('svg:circle', _NS)
                self.assertEqual(len(circles), 4)
                self.assertIn('第 2 窗口 · 4,196 步', ''.join(circles[0].itertext()))
                self.assertAlmostEqual(float(circles[0].attrib['cx']), 85 + .02 * 725)
                lines = series.findall('svg:polyline', _NS)
                self.assertEqual(len(lines), 1)
                self.assertEqual(len(lines[0].attrib['points'].split()), 3)
        self.assertIsNotNone(_svg(html, 'group-bce').find("svg:line[@id='bce-threshold']", _NS))

    def test_stop_mid_window_keeps_attempted_updates_and_missing_test_separate(self) -> None:
        # Nine finished windows plus 1,200 successful full batches of the tenth.
        saved = _saved({'epochs_completed': 9, 'best_reloaded': False}, status='STOPPED',
                       updates=9 * 2098 + 1200, reason='DEADLINE',
                       test={'constant': {'bce': .712345}})
        files = report_files(saved)
        md = files['report.md'].decode()
        for row in ('| 已完成记录窗口 | 9 |', '| 实际 TRAIN 呈现 | 5,018,592 |',
                    '| 实际完整遍历 | 1 |', '| 实际余段行数 | 18,592 |',
                    '| 实际覆盖的不同 TRAIN 行 | 5,000,000 |',
                    '| 优化器更新 | 20,083 | 20,082 |', '| 末权重严格回读 | 否 |',
                    '| 模型 | — | — | — | — | — | — |',
                    '| TRAIN 常数 | — | 0.712345 | — | — | — | — |'):
            self.assertIn(row, md)
        self.assertIn('DEADLINE', md)
        self.assertIn('分组曲线未记录', md)

    def test_tail_batch_and_zero_cover_only_completed_updates(self) -> None:
        for steps, rows in ((0, '0'), (2097, '524,250'), (2098, '524,288'), (2099, '524,538')):
            with self.subTest(steps=steps):
                md = report_files(_saved(status='STOPPED', updates=steps))['report.md'].decode()
                self.assertIn(f'| 实际 TRAIN 呈现 | {rows} |', md)
                self.assertIn('| 实际完整遍历 | 0 |', md)
                self.assertIn(f'| 实际覆盖的不同 TRAIN 行 | {rows} |', md)

    def test_parent_test_rows_and_source_are_bound_to_the_same_seed(self) -> None:
        for seed, bce, accuracy, blocks, digest in (
            (73, '0.6931517', '50.0480%', '0/65,536',
             '95df51c951ff74e99faa932ed76eec7472b3b78023f617c5e86e979e8c8d090f'),
            (71, '0.00018477586', '99.9967%', '65,441/65,536',
             '3af985711d72c375b5cba937454e10b60116c278c45deec458c540246f813252'),
        ):
            with self.subTest(seed=seed):
                files = report_files(_saved(seed=seed, status='STOPPED'))
                for name in ('report.md', 'index.html'):
                    doc = files[name].decode()
                    for value in (f'/{_PARENT}/s{seed}/index.html', f'{_PARENT}-s{seed}',
                                  bce, accuracy, blocks, digest, '0.69314802', '50.0119%',
                                  'TEST 未记录'):
                        self.assertIn(value, doc)
                    self.assertNotIn(f'/{_PARENT}/s{144 - seed}/index.html', doc)

    def test_invalid_values_and_absent_counts_do_not_create_evidence(self) -> None:
        unsafe = '<script>alert(1)</script>|\n[link](https://invalid.example)'
        saved = _saved({'key_id': unsafe, 'epochs_completed': True,
                        'group_train': [_window(True, .22),
                                        {'epoch': 2, 'groups': [{'bce': float('nan')}]},
                                        {'epoch': 3, 'groups': [{'bce': float('inf')}]}]},
                       status='STOPPED', reason=unsafe, panel={'sha256': unsafe},
                       parent_run_id='different-batch')
        files = report_files(saved)
        for name in ('report.md', 'index.html'):
            doc = files[name].decode()
            for value in ('STOPPED', 'TEST 未记录', '分组曲线未记录', 'different-batch'):
                self.assertIn(value, doc)
            for value in ('alert(1)', 'invalid.example', '0.22', 'nan', '50.0480%'):
                self.assertNotIn(value, doc)
        md = files['report.md'].decode()
        self.assertIn('| 实际 TRAIN 呈现 | — |', md)
        self.assertIn('| 已完成记录窗口 | — |', md)
        self.assertIn('| 余 0 | 未记录 | — |', md)
        for bad in ({'run_id': unsafe}, {'run_ref': '../../run.json'}, {'run_sha256': unsafe}):
            with self.assertRaises(ValueError):
                report_files({**saved, **bad})

    def test_saved_step_can_render_without_a_recipe(self) -> None:
        arm = {'train': [{'epoch': 2, 'step': 4177, 'train_bce': .621}],
               'group_train': [_window(2, .62, .63), _window(4, .64)]}
        files = report_files({**_saved(arm, status='STOPPED'), 'recipe': {}})
        md = files['report.md'].decode()
        self.assertIn('| 2 | 4,177 | 524,288 | 0.621 |', md)
        self.assertIn('| 4 | — | 524,288 | — | 0.64', md)
        self.assertIn('缺少更新步坐标', md)
        plot = _svg(files['index.html'].decode(), 'group-bce')
        self.assertIn('第 2 窗口 · 4,177 步', ''.join(plot.itertext()))
        self.assertNotIn('第 4 窗口', ''.join(plot.itertext()))
