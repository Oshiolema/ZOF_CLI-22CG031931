# ZOF_CLI.py
import math
from sympy import sympify, symbols, lambdify
import sys

x = symbols('x')

def parse_function(func_str):
    try:
        expr = sympify(func_str)
        f = lambdify(x, expr, 'math')
        # for derivative we also prepare symbolic derivative
        fprime = lambdify(x, expr.diff(x), 'math')
        return f, fprime, expr
    except Exception as e:
        print("Error parsing function:", e)
        sys.exit(1)

def get_float(prompt, default=None):
    while True:
        try:
            s = input(prompt).strip()
            if s == '' and default is not None:
                return default
            return float(s)
        except:
            print("Enter a valid number.")

def print_table_row(iteration, vals, fvals, err):
    # simple table row printer
    print(f"{iteration:>4} | " + " | ".join(f"{v:>12.8g}" for v in vals) + " | " +
          " | ".join(f"{fv:>12.8g}" for fv in fvals) + f" | {err:>12.8g}")

# Numerical methods
def bisection(f, a, b, tol, maxit):
    fa = f(a); fb = f(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs for bisection.")
    print("Iter |      a       |      b       |      c       |     f(a)      |     f(b)      |     f(c)      |     error")
    c = a
    for i in range(1, maxit+1):
        c_old = c
        c = (a + b)/2.0
        fc = f(c)
        fa = f(a); fb = f(b)
        err = abs(c - c_old) if i>1 else float('nan')
        print_table_row(i, [a, b, c], [fa, fb, fc], err)
        if abs(fc) < tol or (i>1 and err < tol):
            return c, abs(fc), i
        if fa * fc < 0:
            b = c
        else:
            a = c
    return c, abs(f(c)), maxit

def regula_falsi(f, a, b, tol, maxit):
    fa = f(a); fb = f(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs for Regula Falsi.")
    print("Iter |      a       |      b       |      c       |     f(a)      |     f(b)      |     f(c)      |     error")
    c = a
    for i in range(1, maxit+1):
        c_old = c
        c = (a*fb - b*fa)/(fb - fa)
        fc = f(c)
        fa = f(a); fb = f(b)
        err = abs(c - c_old) if i>1 else float('nan')
        print_table_row(i, [a, b, c], [fa, fb, fc], err)
        if abs(fc) < tol or (i>1 and err < tol):
            return c, abs(fc), i
        if fa * fc < 0:
            b = c
            fb = f(b)
        else:
            a = c
            fa = f(a)
    return c, abs(f(c)), maxit

def secant(f, x0, x1, tol, maxit):
    print("Iter |      x0      |      x1      |     f(x0)     |    f(x1)      |     error")
    for i in range(1, maxit+1):
        f0 = f(x0); f1 = f(x1)
        if (f1 - f0) == 0:
            raise ZeroDivisionError("Division by zero in secant formula.")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        err = abs(x2 - x1)
        print_table_row(i, [x0, x1, x2], [f0, f1, f(x2)], err)
        if abs(f(x2)) < tol or err < tol:
            return x2, abs(f(x2)), i
        x0, x1 = x1, x2
    return x2, abs(f(x2)), maxit

def newton_raphson(f, fprime, x0, tol, maxit):
    print("Iter |      x       |    f(x)       |   f'(x)      |    error")
    xk = x0
    for i in range(1, maxit+1):
        fx = f(xk); fpx = fprime(xk)
        if fpx == 0:
            raise ZeroDivisionError("Zero derivative encountered in Newton-Raphson.")
        xnext = xk - fx / fpx
        err = abs(xnext - xk)
        print_table_row(i, [xk, xnext], [fx, fpx], err)
        if abs(fx) < tol or err < tol:
            return xnext, abs(f(xnext)), i
        xk = xnext
    return xk, abs(f(xk)), maxit

def fixed_point_iteration(g_func, x0, tol, maxit):
    # we expect user to provide g(x) such that x = g(x)
    print("Iter |      xk      |     g(xk)     |    error")
    xk = x0
    for i in range(1, maxit+1):
        gx = g_func(xk)
        err = abs(gx - xk)
        print_table_row(i, [xk, gx], [0,0], err)
        if err < tol:
            return gx, err, i
        xk = gx
    return xk, abs(g_func(xk)-xk), maxit

def modified_secant(f, x0, delta, tol, maxit):
    # Modified secant approximates derivative by f(x+delta*x)-f(x) / (delta*x)
    print("Iter |      xk      |     f(xk)     |    approx f'(xk) |   xk+1     |   error")
    xk = x0
    for i in range(1, maxit+1):
        fx = f(xk)
        denom = delta * xk
        if denom == 0:
            raise ZeroDivisionError("delta*xk became zero.")
        approx_fp = (f(xk + denom) - fx) / denom
        if approx_fp == 0:
            raise ZeroDivisionError("Approx derivative became zero.")
        xnext = xk - fx/approx_fp
        err = abs(xnext - xk)
        print_table_row(i, [xk, xnext], [fx, approx_fp], err)
        if abs(fx) < tol or err < tol:
            return xnext, abs(f(xnext)), i
        xk = xnext
    return xk, abs(f(xk)), maxit

def main():
    print("=== Zero Of Functions (ZOF) CLI ===")
    func_str = input("Enter the function in variable x (e.g. x**3 - 2*x - 5): ").strip()
    f, fprime, expr = parse_function(func_str)

    print("Choose method:")
    methods = {
        "1": "Bisection",
        "2": "Regula Falsi",
        "3": "Secant",
        "4": "Newton-Raphson",
        "5": "Fixed Point Iteration",
        "6": "Modified Secant"
    }
    for k,v in methods.items():
        print(f"{k}. {v}")
    choice = input("Enter method number: ").strip()
    tol = get_float("Tolerance (e.g. 1e-6): ", default=1e-6)
    maxit = int(get_float("Max iterations (e.g. 50): ", default=50))

    try:
        if choice == "1":  # Bisection
            a = get_float("Enter a (left endpoint): ")
            b = get_float("Enter b (right endpoint): ")
            root, ferr, iters = bisection(f, a, b, tol, maxit)
        elif choice == "2":  # Regula Falsi
            a = get_float("Enter a (left endpoint): ")
            b = get_float("Enter b (right endpoint): ")
            root, ferr, iters = regula_falsi(f, a, b, tol, maxit)
        elif choice == "3":  # Secant
            x0 = get_float("Enter x0 (first guess): ")
            x1 = get_float("Enter x1 (second guess): ")
            root, ferr, iters = secant(f, x0, x1, tol, maxit)
        elif choice == "4":  # Newton-Raphson
            x0 = get_float("Enter initial guess x0: ")
            root, ferr, iters = newton_raphson(f, fprime, x0, tol, maxit)
        elif choice == "5":  # Fixed Point Iteration
            print("For fixed point, you must enter g(x) such that x = g(x).")
            g_str = input("Enter g(x) (e.g. (x + 5/x**2)/2 ): ").strip()
            try:
                g_expr = sympify(g_str)
                g_func = lambdify(x, g_expr, 'math')
            except Exception as e:
                print("Error parsing g(x):", e); return
            x0 = get_float("Enter initial guess x0: ")
            root, ferr, iters = fixed_point_iteration(g_func, x0, tol, maxit)
        elif choice == "6":  # Modified Secant
            x0 = get_float("Enter initial guess x0: ")
            delta = get_float("Enter delta (small perturbation, e.g. 1e-3): ", default=1e-3)
            root, ferr, iters = modified_secant(f, x0, delta, tol, maxit)
        else:
            print("Invalid choice.")
            return
    except Exception as e:
        print("Method failed with error:", e)
        return

    print("\nFinal result:")
    print("Estimated root:", root)
    print("Function at root (approx):", ferr)
    print("Iterations:", iters)


if __name__ == "__main__":
    main()
