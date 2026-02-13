# Generative Modelling Playground

A playground for generative modelling methods (diffusion, flow matching, etc.).

The codebase is structured around **trainer class flexibility**: a small set of interchangeable trainer classes share a common interface, so you can compare methods (e.g. DDPM, flow matching, drift) with minimal changes to data and evaluation code.
