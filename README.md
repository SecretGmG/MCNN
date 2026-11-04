# MCNN

Two model families for Minecraft neural networks:

- [`ternary/`](ternary/README.md): the streamed hardware model with ternary
  weights, threshold-count activations, cyclic connectivity, and event-ROM export.
- [`binary/`](binary/README.md): the integer-weight model with strict binary
  step activations, optional bounded integer outputs, and a deterministic debug
  network recovered and rewritten from the older MCNN implementation.

Each directory is a separate Python project. Run its commands from that directory.
