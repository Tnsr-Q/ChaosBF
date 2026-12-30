# Experimental browser demo

Use the [local server instructions](README.md#running-the-shipped-demo) to
load the checked-in module. To try your changes, follow the
[build instructions](README.md#building-from-source).

## Reading the display

1. Choose a preset or enter a program under **Initial Code**. The grid is a
   two-dimensional view of one byte tape. The VM supports up to 65,536 cells.
2. Set the initial energy, temperature and seed. Use a nonzero seed for now.
   The browser worker substitutes the current time for zero.
3. Start the simulation. Ticks per frame sets the number of requested
   instructions per update. Compare the VM step counter between updates.
   An unchanged counter can indicate a halt even as the browser keeps drawing.
4. Stop the simulation before changing parameters. Reload the page between
   experiments until [restart handling](https://github.com/Tnsr-Q/ChaosBF/issues/21)
   has been verified.

A short program can use up its energy before the first frame. Try fewer ticks
per frame or a larger energy budget. If initialization fails, check the browser
console and confirm that `worker.js` and `chaosbf_wasm.wasm` load from the
same directory as `index.html`.

See the [runtime notes](README.md#runtime-differences) for operator semantics,
branch hit frequency and genome bank copies. This demo cannot establish
criticality, independently evolving offspring or physical energy consumption.
