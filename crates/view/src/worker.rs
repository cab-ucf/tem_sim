//! Browser: the simulation runs in a Web Worker, so turning a knob never waits for a rebake. The page's loader
//! offers `temSimWorker()`, a worker already running this module; without it the simulation stays on the page.
//! Messages are arrays: to the worker ["lab", name, n], ["set", key, value], ["sample", toml]; back, frames as
//! bytes (`tem::frame`), transferred.
use crate::{Frame, Link, Restart, lab, spawn_sim};
use eframe::egui;
use js_sys::{Array, Uint8Array};
use std::{cell::RefCell, rc::Rc, sync::mpsc};
use wasm_bindgen::{JsCast, JsValue, prelude::*};
use web_sys::{DedicatedWorkerGlobalScope, MessageEvent, Worker};

thread_local!(static WORKER: RefCell<Option<Worker>> = const { RefCell::new(None) });

/// The page's hash, split: `#talos-f200x/03-au-hrtem` = instrument and lab, either may be left out.
fn hash() -> Vec<String> {
    let h = web_sys::window().and_then(|w| w.location().hash().ok()).unwrap_or_default();
    h.trim_start_matches('#').split('/').filter(|p| !p.is_empty()).map(String::from).collect()
}
fn is_instrument(p: &str) -> bool {
    crate::model::INSTRUMENTS.iter().any(|i| i.0 == p)
}

/// Lab named by the page's hash (`#03-au-hrtem`), else the tutorial.
pub fn lab_name() -> String {
    hash().into_iter().find(|p| !is_instrument(p)).unwrap_or_else(|| "00-tutorial".into())
}

/// Instrument named by the page's hash (`#talos-f200x`).
pub fn instrument_name() -> Option<String> {
    // The URL hash wins; otherwise the instrument the page was built for.
    hash().into_iter().find(|p| is_instrument(p)).or(option_env!("TEM_PAGE_INSTRUMENT").filter(|i| !i.is_empty()).map(Into::into))
}

fn post(w: &Worker, parts: &[JsValue]) {
    let _ = w.post_message(&parts.iter().collect::<Array>());
}

/// A sample file dropped on the page must reach the worker's registry too.
pub fn add_sample(text: &str) {
    WORKER.with(|w| if let Some(w) = &*w.borrow() { post(w, &["sample".into(), text.into()]) });
}

/// Page side: controls and restarts go to the worker, frames come back. None when the page offers no worker.
pub fn link(ctx: egui::Context, n: u32) -> Option<Link> {
    let make: js_sys::Function = js_sys::Reflect::get(&js_sys::global(), &"temSimWorker".into()).ok()?.dyn_into().ok()?;
    let w: Worker = make.call0(&JsValue::NULL).ok()?.dyn_into().ok()?;
    let (ftx, frx) = mpsc::channel();
    let on = Closure::<dyn FnMut(MessageEvent)>::new(move |e: MessageEvent| {
        if let Some(f) = decode(&e.data()) {
            let _ = ftx.send(f);
            ctx.request_repaint();
        }
    });
    w.set_onmessage(Some(on.as_ref().unchecked_ref()));
    on.forget();
    if let Some(i) = crate::INSTRUMENT.get() {
        post(&w, &["instrument".into(), i.into()]);
    }
    post(&w, &["lab".into(), lab_name().into(), n.into()]);
    WORKER.with(|c| *c.borrow_mut() = Some(w.clone()));
    let (tx, crx) = mpsc::channel::<(String, f64)>();
    let (stx, srx) = mpsc::channel::<Restart>();
    let pump = move || {
        while let Ok((k, v)) = crx.try_recv() {
            post(&w, &["set".into(), k.into(), v.into()]);
        }
        while let Ok((_, name)) = srx.try_recv() {
            post(&w, &["lab".into(), name.into(), n.into()]);
        }
        true
    };
    Some((tx, stx, frx, Some(Box::new(pump))))
}

/// Worker side: build and step the simulation at 30 Hz, post every frame. `pending`: messages that arrived while
/// the module was starting.
#[wasm_bindgen]
pub fn sim_worker(pending: Array) {
    let scope: DedicatedWorkerGlobalScope = js_sys::global().unchecked_into();
    let link: Rc<RefCell<Option<Link>>> = Rc::default();
    let handle = {
        let link = link.clone();
        move |m: JsValue| {
            let m: Array = m.unchecked_into();
            let (s, f) = (|i| m.get(i).as_string().unwrap_or_default(), |i| m.get(i).as_f64().unwrap_or(0.0));
            let mut l = link.borrow_mut();
            match s(0).as_str() {
                "lab" => match lab(&s(1), f(2) as u32).and_then(|s| tem::sim_from(&s)) {
                    Ok(sim) => match &*l {
                        Some(k) => { let _ = k.1.send((sim, "")); }
                        None => *l = Some(spawn_sim(sim, || ())),
                    },
                    Err(e) => web_sys::console::error_1(&e.into()),
                },
                "instrument" => { let _ = crate::INSTRUMENT.set(s(1)); }
                "set" => if let Some(k) = &*l { let _ = k.0.send((s(1), f(2))); },
                "sample" => { let _ = tem::add_sample(&s(1)); }
                _ => {}
            }
        }
    };
    pending.iter().for_each(&handle);
    let on = Closure::<dyn FnMut(MessageEvent)>::new(move |e: MessageEvent| handle(e.data()));
    scope.set_onmessage(Some(on.as_ref().unchecked_ref()));
    on.forget();
    let post = scope.clone();
    let tick = Closure::<dyn FnMut()>::new(move || {
        let mut l = link.borrow_mut();
        let Some((_, _, frx, Some(pump))) = l.as_mut() else { return };
        pump();
        while let Ok(f) = frx.try_recv() {
            send(&post, &f);
        }
    });
    let _ = scope.set_interval_with_callback_and_timeout_and_arguments_0(tick.as_ref().unchecked_ref(), 33);
    tick.forget();
}

fn send(scope: &DedicatedWorkerGlobalScope, f: &Frame) {
    let mut b = vec![];
    let _ = f.write(&mut b);
    let u = Uint8Array::from(&b[..]);
    let _ = scope.post_message_with_transfer(&u, &Array::of1(&u.buffer()));
}

fn decode(d: &JsValue) -> Option<Frame> {
    Frame::read(&mut &d.dyn_ref::<Uint8Array>()?.to_vec()[..]).ok()
}
