import os
from pathlib import Path
import sys
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

import build_long_lmdb as builder


def resident_reference(model, pixel, scale):
    model.clear_cache()
    for index in range(1 + (pixel.shape[2] - 1) // 4):
        model._enc_conv_idx = [0]
        start, end = (0, 1) if index == 0 else (1 + 4 * (index - 1), 1 + 4 * index)
        chunk = model.encoder(pixel[:, :, start:end],
                              feat_cache=model._enc_feat_map,
                              feat_idx=model._enc_conv_idx)
        out = chunk if index == 0 else torch.cat([out, chunk], 2)
    mu, _ = model.conv1(out).chunk(2, dim=1)
    mu = (mu - scale[0].view(1, model.z_dim, 1, 1, 1)) * scale[1].view(
        1, model.z_dim, 1, 1, 1)
    model.clear_cache()
    return mu


class VaeStreamingTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(9)
        self.model = builder._vae_mod.WanVAE_(
            dim=4, z_dim=16, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
            attn_scales=[], temperal_downsample=[False, True, True],
        ).eval().requires_grad_(False)
        self.scale = [torch.linspace(-1, 1, 16), torch.linspace(0.5, 2, 16)]

    def tearDown(self):
        torch.set_num_threads(self.previous_threads)

    @torch.no_grad()
    def test_chunk_transfers_and_outputs_match_original_encoding(self):
        original_to = torch.Tensor.to
        for frames in (1, 5, 13):
            for contiguous in (False, True):
                with self.subTest(frames=frames, contiguous=contiguous):
                    pixel = torch.randn(1, frames, 16, 16, 3).permute(0, 4, 1, 2, 3)
                    if contiguous:
                        pixel = pixel.contiguous()
                    expected = resident_reference(self.model, pixel, self.scale)
                    transferred = []

                    def transfer(tensor, *args, **kwargs):
                        if (tensor.ndim == 5 and tensor.shape[1] == 3
                                and tensor.untyped_storage().data_ptr()
                                == pixel.untyped_storage().data_ptr()):
                            transferred.append(tensor.shape[2])
                        return original_to(tensor, *args, **kwargs)

                    with mock.patch.object(torch.Tensor, "to", transfer):
                        actual = self.model.encode(pixel, self.scale)
                    self.assertEqual(transferred, [1] + [4] * ((frames - 1) // 4))
                    self.assertTrue(torch.equal(expected, actual))
                    self.assertEqual(actual.shape, (1, 16, (frames - 1) // 4 + 1, 2, 2))
                    self.assertTrue(all(value is None for value in self.model._enc_feat_map))
                    self.assertTrue(torch.equal(actual, self.model.encode(pixel, self.scale)))

    def test_stage2_wrapper_passes_host_input_without_full_transfer(self):
        vae = builder.WanVAE.__new__(builder.WanVAE)
        vae.device = torch.device("cpu")
        vae.mean = torch.zeros(16)
        vae.std = torch.ones(16)
        vae.model = mock.Mock()
        vae.model.encode.return_value = torch.zeros(1, 16, 3, 2, 2)
        pixel = torch.zeros(1, 3, 9, 16, 16)
        original_to = torch.Tensor.to

        def transfer(tensor, *args, **kwargs):
            self.assertIsNot(tensor, pixel, "full video must not be transferred")
            return original_to(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", transfer):
            result = vae.encode(pixel)
        self.assertIs(vae.model.encode.call_args.args[0], pixel)
        self.assertEqual(result.dtype, torch.float16)
        self.assertEqual(result.shape, (1, 3, 16, 2, 2))


if __name__ == "__main__":
    unittest.main()
