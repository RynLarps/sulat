# sulat

draw a digit, a tiny neural network guesses it. runs fully in your browser, no server, no libraries.

**try it:** https://rynlarps.github.io/sulat

## what's inside

- `train.py` trains a small cnn on mnist (the classic 70k handwritten digits set) with pytorch
- the model is tiny on purpose: 2 conv layers + 1 linear layer, only **9,098 weights**. trains in under a minute on cpu
- it gets **98.9%** on the 10k mnist test digits
- the weights get saved to `docs/weights.json` and `docs/net.js` does the math by hand in plain js (i checked it matches pytorch's output)

## how it works (simple version)

1. you draw on a 280x280 canvas
2. it crops your drawing, shrinks it to fit a 20x20 box, and centers it in a 28x28 image. that's how the mnist digits were made, so your drawing looks like what the model was trained on. you can see this little image on the page
3. the cnn looks for small patterns (edges, curves), then bigger ones, then picks which digit fits best
4. the bars show how sure it is for each digit

during training i randomly rotate, zoom and shift the digits a bit so it doesn't break when your drawing is messy or off center

## run it yourself

```
# just the site
cd docs && python3 -m http.server
# open localhost:8000

# retrain (needs torch + numpy, and the 4 mnist .gz files in a folder)
python3 train.py path/to/mnist
```

## credits

mnist by yann lecun, corinna cortes and chris burges
