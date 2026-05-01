import torch
import torch.nn as nn
import math
import random

# Betas are described as a hyperparametr in the UDL. See equation 18.1 
# We want to match the noise generated in the reference diffuser,
# found in https://github.com/bot66/MNISTDiffusion
class Noisifier (nn.Module):
    def __init__(self, num_steps):
        super().__init__()
        epsilon = 0.008
        self.num_steps = num_steps
        steps = torch.linspace(0, num_steps, steps=num_steps+1, dtype=torch.float32)
        f_t=torch.cos(((steps/num_steps+epsilon)/(1.0+epsilon))*math.pi*0.5)**2
        # The calls to register_buffer mean that these tensors will be affected by calls to .to(device)
        self.register_buffer("betas", torch.clip(1.0-f_t[1:]/f_t[:num_steps], 0.0, 0.999))
        # The alpha_t values are the cumulative products of 1-beta_i, from i=1 to t
        # See UDL equations 18.7
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=-1))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - self.alphas_cumprod))

    def z_at_t(self, x_0, t):
        noise=torch.randn_like(x_0)
        with torch.no_grad():
            # See equation 18.7 in UDL
            return self.sqrt_alphas_cumprod.gather(-1,t).reshape(x_0.shape[0],1,1,1)*x_0+ \
                    self.sqrt_one_minus_alphas_cumprod.gather(-1,t).reshape(x_0.shape[0],1,1,1)*noise

    def z_at_random(self, x_0):
        noise=torch.randn_like(x_0)
        # Select random indices
        ts = torch.tensor(random.choices(range(self.num_steps), k=x_0.size(0)), dtype=torch.long)
        with torch.no_grad():
            # See equation 18.7 in UDL
            return self.sqrt_alphas_cumprod.gather(-1, ts).reshape(x_0.size(0), 1, 1, 1)*x_0 + \
                    self.sqrt_one_minus_alphas_cumprod.gather(-1, ts).reshape(x_0.size(0), 1, 1, 1)*noise

    def sample(self, z, t, noise_estimate):
        alpha_t = self.alphas.gather(-1, t).reshape(z.shape[0],1,1,1)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(z.shape[0],1,1,1)
        beta_t = self.betas.gather(-1, t).reshape(z.shape[0],1,1,1)
        # See algorithm 18.2 from the UDL book.
        # This is slightly different as we are decoding to x_0 and back to z_{t-1}, but the form is the same.
        # We are also estimating the variance to improve stability, as noted in section 18.6.4
        # Subtract the noise estimate from the current estimate of z
        x_0_pred = torch.sqrt(1. / alpha_t_cumprod)*z - torch.sqrt(1. / alpha_t_cumprod - 1.) * noise_estimate
        x_0_pred.clamp_(-1., 1.)

        # If this is not the final step, add noise to get to z_{t-1}
        if t[0] > 0:
            alpha_t_cumprod_prev = self.alphas_cumprod.gather(-1, t-1).reshape(z.shape[0],1,1,1)
            mean = (beta_t * torch.sqrt(alpha_t_cumprod_prev) / (1. - alpha_t_cumprod))*x_0_pred + ((1. - alpha_t_cumprod_prev) * torch.sqrt(alpha_t) / (1.0 - alpha_t_cumprod))*z

            var = beta_t * (1.0 - alpha_t_cumprod_prev)/(1.0 - alpha_t_cumprod)
        else:
            mean=(beta_t / (1.0 - alpha_t_cumprod))*x_0_pred
            var = 0.0
        return mean, var
