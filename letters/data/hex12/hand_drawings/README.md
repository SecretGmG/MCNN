# Hand-drawn digits

The first files hold 608 clean digits drawn directly on the 12×12 grid by a language model, 38 per class,
in many styles, sizes and places. The scans and pen strokes hold few such shapes.

- `train_a.txt`, `train_b.txt`: 480 drawings. `experiments/hex12_hand/refine.py`
  keeps four per class for validation.
- `test.txt`: 128 drawings, never used for training or model selection.

Every block is `= class` followed by twelve rows, `#` is a drawn cell.
- `strokes.txt`: 383 drawings as pen strokes, made by a language model in the style
  of the author's saved training drawings. `load_strokes` draws each one with the web
  app's thin and thick pens. A line is `class: x,y x,y / x,y x,y`.
