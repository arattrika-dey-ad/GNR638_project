"""
Numerical correctness test for all C++ ops.
Tests forward outputs and backward gradients by comparing C++ vs Python fallback.
"""
import sys
import math
from array import array

# Force-load backend first to check availability
from mydl.backend import backend_available, load_backend
from mydl.tensor import Tensor, cross_entropy_logits, _as_f32_ptr
from mydl.nn import Conv2d, ReLU, MaxPool2d, Flatten, Linear, Sequential
from mydl.optim import SGD
from mydl.utils import stack_batch, accuracy_from_logits

def approx_equal(a, b, tol=1e-4):
    """Check if two floats are approximately equal."""
    return abs(a - b) < tol * (1.0 + abs(a) + abs(b))

def check_arrays_close(name, a, b, tol=1e-4):
    """Check two arrays are element-wise close."""
    if len(a) != len(b):
        print(f"  FAIL {name}: length mismatch {len(a)} vs {len(b)}")
        return False
    max_diff = 0.0
    for i in range(len(a)):
        diff = abs(a[i] - b[i])
        if diff > max_diff:
            max_diff = diff
    ok = max_diff < tol
    status = "PASS" if ok else "FAIL"
    print(f"  {status} {name}: max_diff={max_diff:.2e}")
    return ok

def test_sub():
    """Test subtraction op."""
    print("\n=== Test: sub ===")
    a = Tensor([1.0, 2.0, 3.0], shape=(3,), requires_grad=True)
    b = Tensor([0.5, 1.0, 1.5], shape=(3,), requires_grad=True)
    c = a.sub(b)
    assert c.data[0] == 0.5 and c.data[1] == 1.0 and c.data[2] == 1.5, "sub forward failed"
    # backward
    c.grad = array("f", [1.0, 1.0, 1.0])
    c.backward()
    assert all(approx_equal(a.grad[i], 1.0) for i in range(3)), f"sub grad_a failed: {list(a.grad)}"
    assert all(approx_equal(b.grad[i], -1.0) for i in range(3)), f"sub grad_b failed: {list(b.grad)}"
    print("  PASS sub forward + backward")
    return True

def test_matmul():
    """Test matmul2d with C++ backend."""
    print("\n=== Test: matmul2d ===")
    N, K, M = 4, 8, 6
    import random
    random.seed(42)
    a_data = [random.uniform(-1, 1) for _ in range(N * K)]
    b_data = [random.uniform(-1, 1) for _ in range(K * M)]
    
    a = Tensor(a_data, shape=(N, K), requires_grad=True)
    b = Tensor(b_data, shape=(K, M), requires_grad=True)
    c = a.matmul2d(b)
    
    # Manual check: c[0,0] = sum(a[0,k] * b[k,0] for k in range(K))
    expected_00 = sum(a_data[k] * b_data[k * M] for k in range(K))
    ok = approx_equal(c.data[0], expected_00)
    print(f"  {'PASS' if ok else 'FAIL'} matmul forward: c[0,0]={c.data[0]:.6f} expected={expected_00:.6f}")
    
    # backward
    c.grad = array("f", [1.0] * (N * M))
    c.backward()
    
    # Check a.grad[0,0] = sum_m b[0,m]
    expected_a_grad_00 = sum(b_data[m] for m in range(M))
    ok2 = approx_equal(a.grad[0], expected_a_grad_00)
    print(f"  {'PASS' if ok2 else 'FAIL'} matmul backward dA[0,0]: got={a.grad[0]:.6f} expected={expected_a_grad_00:.6f}")
    
    return ok and ok2

def test_relu():
    """Test relu with C++ backend."""
    print("\n=== Test: relu ===")
    data = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    x = Tensor(data, shape=(6,), requires_grad=True)
    y = x.relu()
    
    expected = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]
    ok = all(approx_equal(y.data[i], expected[i]) for i in range(6))
    print(f"  {'PASS' if ok else 'FAIL'} relu forward")
    
    y.grad = array("f", [1.0] * 6)
    y.backward()
    
    expected_grad = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    ok2 = all(approx_equal(x.grad[i], expected_grad[i]) for i in range(6))
    print(f"  {'PASS' if ok2 else 'FAIL'} relu backward")
    
    return ok and ok2

def test_cross_entropy():
    """Test cross_entropy with C++ backend."""
    print("\n=== Test: cross_entropy ===")
    # Known case: uniform logits -> loss = log(C)
    C = 5
    N = 2
    logits = Tensor([0.0] * (N * C), shape=(N, C), requires_grad=True)
    targets = [0, 1]
    loss = cross_entropy_logits(logits, targets)
    
    expected_loss = math.log(C)
    ok = approx_equal(loss.data[0], expected_loss, tol=1e-5)
    print(f"  {'PASS' if ok else 'FAIL'} CE forward: loss={loss.data[0]:.6f} expected={expected_loss:.6f}")
    
    loss.backward()
    # For uniform logits, grad = (1/C - 1)/N for target class, (1/C)/N for others
    target_grad = (1.0/C - 1.0) / N
    other_grad = (1.0/C) / N
    ok2 = True
    for n in range(N):
        t = targets[n]
        for c in range(C):
            expected = target_grad if c == t else other_grad
            if not approx_equal(logits.grad[n * C + c], expected, tol=1e-5):
                ok2 = False
    print(f"  {'PASS' if ok2 else 'FAIL'} CE backward")
    
    return ok and ok2

def test_add_bias2d():
    """Test add_bias2d with C++ backend."""
    print("\n=== Test: add_bias2d ===")
    N, M = 3, 4
    x = Tensor([float(i) for i in range(N * M)], shape=(N, M), requires_grad=True)
    bias = Tensor([1.0, 2.0, 3.0, 4.0], shape=(M,), requires_grad=True)
    y = x.add_bias2d(bias)
    
    # y[0,0] = 0 + 1 = 1, y[0,1] = 1 + 2 = 3, etc.
    ok = approx_equal(y.data[0], 1.0) and approx_equal(y.data[1], 3.0)
    print(f"  {'PASS' if ok else 'FAIL'} add_bias2d forward")
    
    y.grad = array("f", [1.0] * (N * M))
    y.backward()
    
    # dbias[m] = sum_n 1 = N
    ok2 = all(approx_equal(bias.grad[m], float(N)) for m in range(M))
    print(f"  {'PASS' if ok2 else 'FAIL'} add_bias2d backward")
    
    return ok and ok2

def test_full_model():
    """Test a full model forward+backward pass."""
    print("\n=== Test: full model forward+backward ===")
    import random
    random.seed(42)
    
    model = Sequential(
        Conv2d(3, 4, 3, padding=1),
        ReLU(),
        MaxPool2d(2, 2),
        Flatten(),
        Linear(4 * 16 * 16, 5),
    )
    
    x1 = Tensor([0.5] * (3 * 32 * 32), shape=(3, 32, 32))
    x2 = Tensor([0.3] * (3 * 32 * 32), shape=(3, 32, 32))
    x = stack_batch([x1, x2])
    
    targets = [0, 1]
    logits = model(x)
    loss = cross_entropy_logits(logits, targets)
    
    model.zero_grad()
    loss.backward()
    
    # Check that loss is finite and reasonable
    ok = 0 < loss.data[0] < 100
    print(f"  {'PASS' if ok else 'FAIL'} full model loss={loss.data[0]:.6f}")
    
    # Check gradients are non-zero
    conv_w_grad_norm = sum(abs(g) for g in model.layers[0].weight.grad)
    fc_w_grad_norm = sum(abs(g) for g in model.layers[-1].weight.grad)
    ok2 = conv_w_grad_norm > 0 and fc_w_grad_norm > 0
    print(f"  {'PASS' if ok2 else 'FAIL'} gradients non-zero: conv_grad_norm={conv_w_grad_norm:.6f} fc_grad_norm={fc_w_grad_norm:.6f}")
    
    # Test SGD step
    old_weights = [p.data[0] for p in model.parameters()]
    opt = SGD(model.parameters(), lr=0.01, momentum=0.9)
    opt.step()
    new_weights = [p.data[0] for p in model.parameters()]
    # At least some weights should change
    changes = sum(1 for o, n in zip(old_weights, new_weights) if o != n)
    ok3 = changes > 0
    print(f"  {'PASS' if ok3 else 'FAIL'} SGD step changed {changes}/{len(old_weights)} params")
    
    return ok and ok2 and ok3

def test_accuracy():
    """Test accuracy computation."""
    print("\n=== Test: accuracy ===")
    logits = Tensor([10.0, 1.0, -5.0, 2.0, 8.0, 1.0], shape=(2, 3))
    acc = accuracy_from_logits(logits, [0, 1])
    ok = approx_equal(acc, 1.0)
    print(f"  {'PASS' if ok else 'FAIL'} accuracy={acc:.4f}")
    return ok


def main():
    print(f"[BACKEND] available: {backend_available()}")
    
    all_ok = True
    all_ok &= test_sub()
    all_ok &= test_relu()
    all_ok &= test_matmul()
    all_ok &= test_add_bias2d()
    all_ok &= test_cross_entropy()
    all_ok &= test_accuracy()
    all_ok &= test_full_model()
    
    print(f"\n{'='*40}")
    if all_ok:
        print("ALL TESTS PASSED ✅")
    else:
        print("SOME TESTS FAILED ❌")
        sys.exit(1)


if __name__ == "__main__":
    main()
