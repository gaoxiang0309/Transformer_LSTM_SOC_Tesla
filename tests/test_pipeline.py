"""自动检查脚本：验证时间索引、两阶段融合、因果性和权重重载。

使用人工构造的小数组与小模型，不运行400轮训练，也不依赖正式测试集调参。
运行方式：在项目目录执行python -m unittest discover -s tests -v。
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from config import Config
from model.tf_model import make_model
from model.lstm_model import LSTMSOC
from model.train_utils import make_fused_sequences, save_checkpoint, restore
from tools.data_loader import Sequence, WindowDataset


class PipelineTests(unittest.TestCase):
    """使用小型模型检查时序索引与训练管线的关键约束。"""

    def setUp(self):
        """每个用例开始前固定线程、随机种子和小模型配置。"""
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.cfg = Config().smoke_config()

    def sequence(self, n=40, value=0):
        """构造N行输入（3或4维）与递增SOC标签，方便核对窗口位置。"""
        x = np.full((n, self.cfg.input_features), value, dtype="float32")
        y = np.arange(n, dtype="float32") / n
        return Sequence("example", x, y)

    def test_windows_never_cross_sequences(self):
        """检查两个不同数值的序列不会被同一个窗口混合，且标签对应末端。"""
        a, b = self.sequence(20, 1), self.sequence(20, 2)
        ds = WindowDataset([a, b], 16)
        self.assertEqual(len(ds), 10)
        self.assertTrue(torch.all(ds[4][0] == 1))
        self.assertTrue(torch.all(ds[5][0] == 2))
        self.assertEqual(ds[0][3], 15)
        self.assertAlmostEqual(ds[0][1].item(), float(a.y[15]))

    def test_fusion_alignment_and_no_truth_in_fourth_feature(self):
        """检查两级有效起点与样本数，并证明改变标签不会改变第四维q。"""

        class Dummy(torch.nn.Module):
            """可预测固定初估的模拟模型，便于检查第四维来源。"""

            def forward(self, x):
                """只从输入计算模拟q，不读取真实SOC标签。"""
                return x[:, -1, 0] + 0.125

        sequence = self.sequence()
        fused = make_fused_sequences(Dummy(), [sequence], self.cfg, torch.device("cpu"))[0]
        ds = WindowDataset([fused], self.cfg.short_window)
        self.assertEqual(len(ds), 40 - 16 - 4 + 2)
        self.assertEqual(fused.offset + ds[0][3], 16 + 4 - 2)
        self.assertTrue(np.all(fused.x[:, self.cfg.input_features] == 0.125))
        changed = Sequence(sequence.name, sequence.x, sequence.y + 100)
        other = make_fused_sequences(Dummy(), [changed], self.cfg, torch.device("cpu"))[0]
        np.testing.assert_array_equal(fused.x, other.x)

    def test_future_input_does_not_change_past_estimate(self):
        """修改第25点之后的数据，确认更早的q不变且初估模型参数被冻结。"""
        model = make_model(self.cfg).eval()
        sequence = self.sequence(36)
        original = make_fused_sequences(model, [sequence], self.cfg, torch.device("cpu"))[0]
        altered = sequence.x.copy()
        altered[25:] = 100
        changed = make_fused_sequences(
            model, [Sequence("changed", altered, sequence.y)], self.cfg, torch.device("cpu")
        )[0]
        # q追加在输入特征之后，索引为cfg.input_features。
        np.testing.assert_array_equal(
            original.x[:10, self.cfg.input_features],
            changed.x[:10, self.cfg.input_features],
        )
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_transformer_can_read_fewer_columns_than_lstm(self):
        """q_v模式只把[V,I,T]送入Transformer，融合仍保留四维基础输入。"""
        cfg = Config(q_input_features=3).smoke_config()

        class FeatureCountingDummy(torch.nn.Module):
            """检查q生成时的输入列数，并返回末端第一列作为模拟q。"""

            def forward(self, x):
                self.last_features = x.shape[-1]
                return x[:, -1, 0]

        model = FeatureCountingDummy()
        fused = make_fused_sequences(
            model, [self.sequence()], cfg, torch.device("cpu")
        )[0]
        self.assertEqual(model.last_features, 3)
        self.assertEqual(fused.x.shape[1], cfg.lstm_input_features)
        self.assertEqual(fused.x.shape[1], 8)
        qv_model = make_model(cfg)
        output = qv_model(torch.randn(2, cfg.long_window, cfg.q_input_features))
        self.assertEqual(tuple(output.shape), (2,))

    def test_delta_ah_uses_history_before_transformer_crop(self):
        """长窗预热结束时的dAh应使用原序列已有历史，而不是从零开始。"""
        cfg = Config().smoke_config()
        n = 40
        x = np.zeros((n, cfg.input_features), dtype="float32")
        x[:, 3] = np.arange(n, dtype="float32") / 100.0
        y = np.linspace(0.0, 1.0, n, dtype="float32")
        sequence = Sequence("ah_history", x, y)

        class Dummy(torch.nn.Module):
            """返回固定q，避免测试依赖模型权重。"""

            def forward(self, values):
                return torch.zeros(values.shape[0])

        fused = make_fused_sequences(Dummy(), [sequence], cfg, torch.device("cpu"))[0]
        # smoke配置的长窗为16，首个融合点对应原序列第15点。
        # dAh_300在这里使用可用的16点历史，物理Ah差值为(15-0)/100*1.4。
        self.assertAlmostEqual(float(fused.x[0, 7]), 0.21, places=6)

    def test_history_statistics_are_causal_and_appended(self):
        """历史统计只使用当前及过去数据，并追加在原有融合列之后。"""
        cfg = Config(use_history_stats=True).smoke_config()
        n = 40
        x = np.zeros((n, cfg.input_features), dtype="float32")
        x[:, 0] = np.arange(n, dtype="float32") / 100.0
        x[:, 1] = np.arange(n, dtype="float32") / 200.0
        y = np.linspace(0.0, 1.0, n, dtype="float32")
        sequence = Sequence("history_stats", x, y)

        class Dummy(torch.nn.Module):
            """返回固定q，避免测试依赖模型权重。"""

            def forward(self, values):
                return torch.zeros(values.shape[0])

        fused = make_fused_sequences(Dummy(), [sequence], cfg, torch.device("cpu"))[0]
        self.assertEqual(fused.x.shape[1], cfg.lstm_input_features)
        self.assertEqual(fused.x.shape[1], 12)
        # 首个融合点对应原序列第15点，history_window=60时使用已有的16点截短均值。
        np.testing.assert_allclose(
            fused.x[0, 8:12],
            np.asarray([0.075, 0.0375, 0.075, 0.0375], dtype="float32"),
            rtol=0,
            atol=1e-6,
        )

    def test_load_statistics_are_causal_and_appended(self):
        """负载RMS和正电流比例只使用当前及过去数据，并追加两列。"""
        cfg = Config(use_load_stats=True).smoke_config()
        n = 40
        x = np.zeros((n, cfg.input_features), dtype="float32")
        raw_current = np.arange(n, dtype="float64")
        x[:, 1] = ((raw_current - cfg.current_norm_low) /
                   (cfg.current_norm_high - cfg.current_norm_low)).astype("float32")
        y = np.linspace(0.0, 1.0, n, dtype="float32")
        sequence = Sequence("load_stats", x, y)

        class Dummy(torch.nn.Module):
            """返回固定q，避免测试依赖模型权重。"""

            def forward(self, values):
                return torch.zeros(values.shape[0])

        fused = make_fused_sequences(Dummy(), [sequence], cfg, torch.device("cpu"))[0]
        self.assertEqual(fused.x.shape[1], cfg.lstm_input_features)
        self.assertEqual(fused.x.shape[1], 10)
        current_scale = max(abs(cfg.current_norm_low), abs(cfg.current_norm_high))
        expected_rms = np.sqrt(np.mean(raw_current[:16] ** 2)) / current_scale
        np.testing.assert_allclose(
            fused.x[0, 8:10],
            np.asarray([expected_rms, 15.0 / 16.0], dtype="float32"),
            rtol=0,
            atol=1e-6,
        )
        altered = x.copy()
        altered[25:, 1] = 100.0
        changed = make_fused_sequences(
            Dummy(), [Sequence("load_stats_changed", altered, y)], cfg, torch.device("cpu")
        )[0]
        np.testing.assert_array_equal(fused.x[:10, 8:10], changed.x[:10, 8:10])

    def test_temperature_statistics_are_causal_and_appended(self):
        """温度均值和温度偏差只使用当前及过去数据，并追加两列。"""
        cfg = Config(use_temp_stats=True).smoke_config()
        n = 40
        x = np.zeros((n, cfg.input_features), dtype="float32")
        raw_temperature = np.arange(n, dtype="float64")
        x[:, 2] = ((raw_temperature - cfg.temperature_norm_low) /
                   (cfg.temperature_norm_high - cfg.temperature_norm_low)).astype("float32")
        y = np.linspace(0.0, 1.0, n, dtype="float32")
        sequence = Sequence("temp_stats", x, y)

        class Dummy(torch.nn.Module):
            """返回固定q，避免测试依赖模型权重。"""

            def forward(self, values):
                return torch.zeros(values.shape[0])

        fused = make_fused_sequences(Dummy(), [sequence], cfg, torch.device("cpu"))[0]
        self.assertEqual(fused.x.shape[1], cfg.lstm_input_features)
        self.assertEqual(fused.x.shape[1], 10)
        temperature_span = cfg.temperature_norm_high - cfg.temperature_norm_low
        expected_mean = (7.5 - cfg.temperature_norm_low) / temperature_span
        expected_deviation = 7.5 / temperature_span
        np.testing.assert_allclose(
            fused.x[0, 8:10],
            np.asarray([expected_mean, expected_deviation], dtype="float32"),
            rtol=0,
            atol=1e-6,
        )
        altered = x.copy()
        altered[25:, 2] = 100.0
        changed = make_fused_sequences(
            Dummy(), [Sequence("temp_stats_changed", altered, y)], cfg, torch.device("cpu")
        )[0]
        np.testing.assert_array_equal(fused.x[:10, 8:10], changed.x[:10, 8:10])

    def test_lstm_input_expansion_preserves_old_weights(self):
        """新增历史统计列时，旧LSTM输入投影的已有列仍能warm-start。"""
        old_cfg = Config().smoke_config()
        new_cfg = Config(use_history_stats=True).smoke_config()
        old_model = LSTMSOC(old_cfg)
        new_model = LSTMSOC(new_cfg)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lstm.pt"
            save_checkpoint(path, {"model": old_model.state_dict()})
            restore(
                new_model,
                path,
                torch.device("cpu"),
                strict=False,
                allow_input_expansion=True,
            )
        torch.testing.assert_close(
            new_model.lstm.weight_ih_l0[:, : old_cfg.lstm_input_features],
            old_model.lstm.weight_ih_l0,
            rtol=0,
            atol=0,
        )

    def test_model_gradients_and_variable_window_length(self):
        """检查不同长度输入的输出形状、梯度有限性和每头key维度。"""
        model = make_model(self.cfg)
        for length in (8, 16):
            out = model(torch.randn(2, length, self.cfg.input_features))
            self.assertEqual(tuple(out.shape), (2,))
            out.square().mean().backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        )
        # 每头key维度必须等于 d_model/n_heads；基线为3，本轮容量提升后为8。
        self.assertEqual(
            model.encoder.layers[0].self_attn.d_k, self.cfg.d_model // self.cfg.n_heads
        )
        lstm = LSTMSOC(self.cfg)
        self.assertEqual(
            tuple(lstm(torch.randn(2, 4, self.cfg.lstm_input_features)).shape), (2,)
        )

    def test_checkpoint_roundtrip(self):
        """保存并重载同一模型，要求固定输入的预测逐值一致。"""
        model = make_model(self.cfg).eval()
        x = torch.randn(2, 16, self.cfg.input_features)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            save_checkpoint(path, {"model": model.state_dict()})
            restored = make_model(self.cfg)
            restore(restored, path, torch.device("cpu"))
            torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
