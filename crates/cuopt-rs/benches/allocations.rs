//! Count allocations independently of timing benchmarks.
use cuopt_rs::{LinearExpr, Model, Variable};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Counted;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: all allocation operations delegate to System with the original layout
// and pointer.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);

        // SAFETY: caller satisfies the GlobalAlloc layout contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: caller supplies the original allocation and layout.
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);

        // SAFETY: caller satisfies GlobalAlloc's reallocation contract.
        unsafe { System.realloc(pointer, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: Counted = Counted;

fn count(label: &str, action: impl FnOnce()) {
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    action();
    let count = ALLOCATIONS.load(Ordering::Relaxed) - before;
    println!("{label}: {count} allocations/reallocations");
}
fn main() {
    let mut model = Model::new();
    let variables = model.add_variables([Variable::continuous(); 5000]).unwrap();
    let (x, y) = (variables[0], variables[1]);

    count("5000 single-variable affine expressions", || {
        for &x in &variables {
            black_box(LinearExpr::from(x));
        }
    });

    count("5000 variable products", || {
        for &x in &variables {
            black_box(x * x);
        }
    });

    count("5000 two-term affine expressions", || {
        for _ in 0..5000 {
            black_box(x + y);
        }
    });

    count("bulk affine expression (5000 terms)", || {
        black_box(LinearExpr::from_terms(variables.iter().map(|&x| (x, 1.0))));
    });

    count("5000 single-variable objective replacements", || {
        for &x in &variables {
            model.minimize(x).unwrap();
        }
    });

    count("5000 single-variable row insertions", || {
        for &x in &variables {
            model.add_constraint(x.leq(2.0)).unwrap();
        }
    });

    println!(
        "expression sizes: linear={}, quadratic={}",
        std::mem::size_of::<LinearExpr>(),
        std::mem::size_of::<cuopt_rs::QuadraticExpr>()
    );
}
