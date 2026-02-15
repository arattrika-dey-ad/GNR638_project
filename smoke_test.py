
from mydl.tensor import Tensor, cross_entropy_logits
from mydl.nn import Conv2d, ReLU, MaxPool2d, Flatten, Linear, Sequential
from mydl.utils import stack_batch, accuracy_from_logits

def main():
    # dummy batch: 2 images, 3x32x32 all zeros
    x1 = Tensor([0.0]*(3*32*32), shape=(3,32,32))
    x2 = Tensor([0.0]*(3*32*32), shape=(3,32,32))
    x = stack_batch([x1,x2])

    model = Sequential(
        Conv2d(3, 4, 3, padding=1),
        ReLU(),
        MaxPool2d(2,2),
        Flatten(),
        Linear(4*16*16, 5)
    )
    logits = model(x)
    y = [0,1]
    loss = cross_entropy_logits(logits, y)
    loss.backward()
    print("ok: loss=", loss.data[0], "logits_shape=", logits.shape, "w_grad_norm=", sum(abs(g) for g in model.layers[0].weight.grad))

if __name__ == "__main__":
    main()
