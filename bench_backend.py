# bench_backend.py
import time
from mydl.tensor import Tensor, cross_entropy_logits
from mydl.nn import Conv2d, ReLU, MaxPool2d, Flatten, Linear, Sequential
from mydl.backend import backend_available

def l2_norm(v):
    return (sum(x*x for x in v) ** 0.5) if v else 0.0

def main():
    print("[BACKEND] available:", backend_available())

    model = Sequential(
        Conv2d(3, 16, 3, stride=1, padding=1),
        ReLU(),
        MaxPool2d(2),
        Flatten(),
        Linear(16*16*16, 10),
    )

    x = Tensor([0.1]*(8*3*32*32), shape=(8,3,32,32), requires_grad=False)
    y = [i % 10 for i in range(8)]

    # warmup
    for _ in range(2):
        logits = model(x)
        loss = cross_entropy_logits(logits, y)
        loss.backward()
        model.zero_grad()

    # benchmark
    iters = 10
    t0 = time.time()
    for _ in range(iters):
        logits = model(x)
        loss = cross_entropy_logits(logits, y)
        loss.backward()
        model.zero_grad()
    dt = time.time() - t0
    print(f"[BENCH] {iters} iters batch=8 -> {dt:.3f}s ({dt/iters:.3f}s/iter)")

    # one final backward WITHOUT zeroing (so grads are non-zero when printed)
    logits = model(x)
    loss = cross_entropy_logits(logits, y)
    loss.backward()

    conv = model.layers[0]
    fc = model.layers[-1]
    print("[GRAD] conv_w:", l2_norm(conv.weight.grad))
    print("[GRAD] fc_w  :", l2_norm(fc.weight.grad))

if __name__ == "__main__":
    main()
