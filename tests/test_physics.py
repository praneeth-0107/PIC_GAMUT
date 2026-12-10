"""Small mathematical and differentiability checks for the physical model."""
import unittest
import torch
from utils.color_utils import srgb_to_linear, linear_to_srgb
from models.display_model import DisplayModel
from models.network import PICGamutNet

class PhysicsTests(unittest.TestCase):
    def test_srgb_transfer_roundtrip(self):
        x=torch.tensor([0.0,0.0031308,0.04045,0.18,0.5,1.0])
        self.assertTrue(torch.allclose(linear_to_srgb(srgb_to_linear(x)),x,atol=2e-5))

    def test_neutral_color_xyz(self):
        model=DisplayModel(bisection_steps=5)
        x=torch.full((1,3,4,4),0.5)
        out,aux=model(x,torch.zeros((1,1,4,4)),torch.zeros((1,1,4,4)),boundary_aware=False)
        self.assertEqual(tuple(out.shape),tuple(x.shape))
        self.assertTrue(torch.isfinite(out).all())
        expected=torch.tensor([0.95047,1.0,1.08883]).view(1,3,1,1)*(0.5/12.92 if 0.5<=0.04045 else ((0.5+0.055)/1.055)**2.4)
        self.assertTrue(torch.allclose(aux['xyz'],expected.expand_as(aux['xyz']),atol=2e-3))

    def test_gradients_through_display_and_fields(self):
        x=torch.rand(1,3,16,16)
        net=PICGamutNet(width=8)
        display=DisplayModel(bisection_steps=4)
        fields=net(x); y,aux=display(x,fields['eotf'],fields['curvature'])
        loss=y.mean()+aux['xyz'].mean(); loss.backward()
        self.assertTrue(torch.isfinite(net.head.weight.grad).all())
        self.assertGreater(float(net.head.weight.grad.abs().sum()),0)

    def test_supported_static_trajectories_are_finite(self):
        x=torch.rand(1,3,8,8); model=DisplayModel(bisection_steps=3)
        for name in ('straight','fixed_curvature','logarithmic_spiral','archimedean_spiral',
                     'spline','boundary_dependent','boundary_normal_tangential'):
            mapped,aux=model(x,trajectory=name)
            self.assertTrue(torch.isfinite(mapped).all(),name)
            self.assertTrue(torch.isfinite(aux['chromaticity']).all(),name)

if __name__=='__main__': unittest.main()
