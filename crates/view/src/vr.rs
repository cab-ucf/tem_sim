//! Headset mode (`tem-view --vr`, feature `vr`): OpenXR on Vulkan, wgpu wrapped around the runtime's device.
//! Same room, twin and renderer as the console, drawn per eye at the runtime's resolution, room-scale.
//! Right controller: point (the knob glows), thumbstick up/down turns it, left/right its second axis,
//! trigger presses buttons. Left thumbstick walks; its click toggles the cutaway.
use crate::*;
use ash::vk::{self, Handle};
use glam::Quat;
use openxr as xr;

const VK_COLOR: vk::Format = vk::Format::R8G8B8A8_SRGB;
type Vk = wgpu::hal::api::Vulkan;

fn proj(f: xr::Fovf) -> Mat4 {
    let (l, r, u, d) = (f.angle_left.tan(), f.angle_right.tan(), f.angle_up.tan(), f.angle_down.tan());
    let (n, fa) = (0.03, 40.0);
    Mat4::from_cols_array(&[2.0 / (r - l), 0.0, 0.0, 0.0, 0.0, 2.0 / (u - d), 0.0, 0.0, (r + l) / (r - l), (u + d) / (u - d), fa / (n - fa), -1.0, 0.0, 0.0, n * fa / (n - fa), 0.0])
}

fn pose(p: xr::Posef) -> Mat4 {
    let (q, t) = (p.orientation, p.position);
    Mat4::from_rotation_translation(Quat::from_xyzw(q.x, q.y, q.z, q.w), Vec3::new(t.x, t.y, t.z))
}

pub fn run(m: Model, sim: twin_core::Sim, n: u32, names: Vec<String>, title: String) -> Result<(), String> {
    let e = |x: &dyn std::fmt::Display| x.to_string();
    // Distros often ship only the versioned loader name.
    let entry = unsafe { xr::Entry::load().or_else(|_| xr::Entry::load_from(std::path::Path::new("libopenxr_loader.so.1"))) }.map_err(|x| format!("OpenXR loader not found: {x}"))?;
    if !entry.enumerate_extensions().map_err(|x| e(&x))?.khr_vulkan_enable2 {
        return Err("OpenXR runtime lacks XR_KHR_vulkan_enable2".into());
    }
    let mut ext = xr::ExtensionSet::default();
    ext.khr_vulkan_enable2 = true;
    let info = xr::ApplicationInfo { application_name: "tem-view", application_version: 1, engine_name: "temtwin", engine_version: 1, api_version: xr::Version::new(1, 0, 0) };
    let inst = entry.create_instance(&info, &ext, &[]).map_err(|x| e(&x))?;
    let system = inst.system(xr::FormFactor::HEAD_MOUNTED_DISPLAY).map_err(|x| format!("no headset: {x}"))?;
    inst.graphics_requirements::<xr::Vulkan>(system).map_err(|x| e(&x))?;

    // Vulkan instance and device through the runtime, then wrapped for wgpu.
    let vk_entry = unsafe { ash::Entry::load() }.map_err(|x| e(&x))?;
    let flags = wgpu::InstanceFlags::empty();
    let iexts = wgpu::hal::vulkan::Instance::desired_extensions(&vk_entry, vk::API_VERSION_1_2, flags).map_err(|x| e(&x))?;
    let iext_ptrs: Vec<_> = iexts.iter().map(|x| x.as_ptr()).collect();
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&iext_ptrs);
    let gipa = unsafe { std::mem::transmute::<vk::PFN_vkGetInstanceProcAddr, _>(vk_entry.static_fn().get_instance_proc_addr) };
    let raw_inst = unsafe { inst.create_vulkan_instance(system, gipa, &ici as *const _ as *const _) }.map_err(|x| e(&x))?.map_err(|r| format!("vkCreateInstance: {r}"))?;
    let vk_inst = unsafe { ash::Instance::load(vk_entry.static_fn(), vk::Instance::from_raw(raw_inst as _)) };
    let phys = vk::PhysicalDevice::from_raw(unsafe { inst.vulkan_graphics_device(system, raw_inst) }.map_err(|x| e(&x))? as _);
    let hal_inst = unsafe { wgpu::hal::vulkan::Instance::from_raw(vk_entry.clone(), vk_inst.clone(), vk::API_VERSION_1_2, 0, None, iexts, flags, Default::default(), false, Some(Box::new(|| ()))) }.map_err(|x| e(&x))?;
    let hal_adapter = hal_inst.expose_adapter(phys).ok_or("Vulkan device unusable")?;
    let features = wgpu::Features::empty();
    let limits = wgpu::Limits::default();
    let dexts = hal_adapter.adapter.required_device_extensions(features);
    let dext_ptrs: Vec<_> = dexts.iter().map(|x| x.as_ptr()).collect();
    let family = unsafe { vk_inst.get_physical_device_queue_family_properties(phys) }.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS)).ok_or("no graphics queue")? as u32;
    let prio = [1.0];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
    let mut pdf = hal_adapter.adapter.physical_device_features(&dexts, features);
    let dci = pdf.add_to_device_create(vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&dext_ptrs));
    let raw_dev = unsafe { inst.create_vulkan_device(system, gipa, phys.as_raw() as _, &dci as *const _ as *const _) }.map_err(|x| e(&x))?.map_err(|r| format!("vkCreateDevice: {r}"))?;
    let vk_dev = unsafe { ash::Device::load(vk_inst.fp_v1_0(), vk::Device::from_raw(raw_dev as _)) };
    let open = unsafe { hal_adapter.adapter.device_from_raw(vk_dev, Some(Box::new(|| ())), &dexts, features, &limits, &Default::default(), family, 0) }.map_err(|x| e(&x))?;
    let wi = unsafe { wgpu::Instance::from_hal::<Vk>(hal_inst) };
    let adapter = unsafe { wi.create_adapter_from_hal(hal_adapter) };
    let (dev, queue) = unsafe { adapter.create_device_from_hal(open, &wgpu::DeviceDescriptor { required_features: features, required_limits: limits, ..Default::default() }) }.map_err(|x| e(&x))?;

    let sci = xr::vulkan::SessionCreateInfo { instance: raw_inst, physical_device: phys.as_raw() as _, device: raw_dev, queue_family_index: family, queue_index: 0 };
    let (session, mut waiter, mut stream) = unsafe { inst.create_session::<xr::Vulkan>(system, &sci) }.map_err(|x| e(&x))?;
    let space = session.create_reference_space(xr::ReferenceSpaceType::STAGE, xr::Posef::IDENTITY).or_else(|_| session.create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)).map_err(|x| e(&x))?;

    // Controls.
    let set = inst.create_action_set("twin", "Twin", 0).map_err(|x| e(&x))?;
    let aim = set.create_action::<xr::Posef>("aim", "Aim", &[]).map_err(|x| e(&x))?;
    let grip = set.create_action::<xr::Posef>("grip", "Grip", &[]).map_err(|x| e(&x))?;
    let select = set.create_action::<bool>("select", "Select", &[]).map_err(|x| e(&x))?;
    let turn = set.create_action::<xr::Vector2f>("turn", "Turn", &[]).map_err(|x| e(&x))?;
    let walk = set.create_action::<xr::Vector2f>("walk", "Walk", &[]).map_err(|x| e(&x))?;
    let cut = set.create_action::<bool>("cutaway", "Cutaway", &[]).map_err(|x| e(&x))?;
    let path = |s: &str| inst.string_to_path(s).unwrap();
    for (profile, sel, sticks) in [("/interaction_profiles/oculus/touch_controller", "trigger/value", true), ("/interaction_profiles/valve/index_controller", "trigger/click", true), ("/interaction_profiles/khr/simple_controller", "select/click", false)] {
        let mut b = vec![xr::Binding::new(&aim, path("/user/hand/right/input/aim/pose")), xr::Binding::new(&grip, path("/user/hand/left/input/grip/pose")), xr::Binding::new(&select, path(&format!("/user/hand/right/input/{sel}")))];
        if sticks {
            b.extend([xr::Binding::new(&turn, path("/user/hand/right/input/thumbstick")), xr::Binding::new(&walk, path("/user/hand/left/input/thumbstick")), xr::Binding::new(&cut, path("/user/hand/left/input/thumbstick/click"))]);
        }
        let _ = inst.suggest_interaction_profile_bindings(path(profile), &b);
    }
    session.attach_action_sets(&[&set]).map_err(|x| e(&x))?;
    let aim_space = aim.create_space(session.clone(), xr::Path::NULL, xr::Posef::IDENTITY).map_err(|x| e(&x))?;
    let grip_space = grip.create_space(session.clone(), xr::Path::NULL, xr::Posef::IDENTITY).map_err(|x| e(&x))?;

    // One swapchain per eye, its images wrapped as wgpu textures.
    let vcv = inst.enumerate_view_configuration_views(system, xr::ViewConfigurationType::PRIMARY_STEREO).map_err(|x| e(&x))?;
    let (w, h) = (vcv[0].recommended_image_rect_width, vcv[0].recommended_image_rect_height);
    let mut eyes = vec![];
    for _ in 0..2 {
        let sc = session
            .create_swapchain(&xr::SwapchainCreateInfo { create_flags: xr::SwapchainCreateFlags::EMPTY, usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT, format: VK_COLOR.as_raw() as _, sample_count: 1, width: w, height: h, face_count: 1, array_size: 1, mip_count: 1 })
            .map_err(|x| e(&x))?;
        let views: Vec<wgpu::TextureView> = sc
            .enumerate_images()
            .map_err(|x| e(&x))?
            .into_iter()
            .map(|img| {
                let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
                let hal = unsafe {
                    dev.as_hal::<Vk>().unwrap().texture_from_raw(
                        vk::Image::from_raw(img),
                        &wgpu::hal::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: gpu::COLOR, usage: wgpu::TextureUses::COLOR_TARGET, memory_flags: wgpu::hal::MemoryFlags::empty(), view_formats: vec![] },
                        Some(Box::new(|| ())),
                        wgpu::hal::vulkan::TextureMemory::External,
                    )
                };
                let t = unsafe { dev.create_texture_from_hal::<Vk>(hal, &wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: gpu::COLOR, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] }, wgpu::TextureUses::UNINITIALIZED) };
                t.create_view(&Default::default())
            })
            .collect();
        eyes.push((sc, views));
    }

    let mut app = App::build(&egui::Context::default(), &dev, &adapter, &queue, m, sim, n, names);
    (app.view, app.title) = (View::Seat, title);
    // The stage origin stands in front of the console; walking moves it.
    let (mut origin, mut running, mut buf, mut frames) = (app.m.console.transform_point3(Vec3::new(0.0, 0.0, 1.05)), false, xr::EventDataBuffer::new(), 0u64);
    let (mut last_sel, mut last_cut, mut rep, mut t0) = (false, false, 0.0f32, Instant::now());
    let shot = std::env::var("TEM_SHOT").ok();
    eprintln!("tem-view: headset {w}x{h} per eye");
    loop {
        while let Some(ev) = inst.poll_event(&mut buf).map_err(|x| e(&x))? {
            match ev {
                xr::Event::SessionStateChanged(s) => match {
                    eprintln!("tem-view: session {:?}", s.state());
                    s.state()
                } {
                    xr::SessionState::READY => {
                        session.begin(xr::ViewConfigurationType::PRIMARY_STEREO).map_err(|x| e(&x))?;
                        running = true;
                    }
                    xr::SessionState::STOPPING => {
                        session.end().map_err(|x| e(&x))?;
                        running = false;
                    }
                    xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => return Ok(()),
                    _ => {}
                },
                xr::Event::InstanceLossPending(_) => return Ok(()),
                _ => {}
            }
        }
        if app.poll() {
            return Ok(());
        }
        if !running {
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }
        let fs = waiter.wait().map_err(|x| e(&x))?;
        stream.begin().map_err(|x| e(&x))?;
        if !fs.should_render {
            stream.end(fs.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[]).map_err(|x| e(&x))?;
            continue;
        }
        let dt = t0.elapsed().as_secs_f32().min(0.1);
        t0 = Instant::now();
        session.sync_actions(&[(&set).into()]).map_err(|x| e(&x))?;
        let (_, views) = session.locate_views(xr::ViewConfigurationType::PRIMARY_STEREO, fs.predicted_display_time, &space).map_err(|x| e(&x))?;
        let world = Mat4::from_translation(origin);
        let head = world * pose(views[0].pose);

        // Walk where the head faces (yaw only); cutaway toggle.
        let st = walk.state(&session, xr::Path::NULL).map(|s| s.current_state).unwrap_or(xr::Vector2f { x: 0.0, y: 0.0 });
        let fwd = (head.transform_vector3(-Vec3::Z) * Vec3::new(1.0, 0.0, 1.0)).normalize_or_zero();
        origin += (fwd * st.y + fwd.cross(Vec3::Y) * st.x) * 1.2 * dt;
        let c = cut.state(&session, xr::Path::NULL).map(|s| s.current_state).unwrap_or(false);
        if c && !last_cut {
            app.cut ^= true;
        }
        last_cut = c;

        // Right hand: ray to the nearest knob within its radius, turn with the stick, press with the trigger.
        app.hands = [None; 3];
        if let Ok(g) = grip_space.locate(&space, fs.predicted_display_time) {
            if g.location_flags.contains(xr::SpaceLocationFlags::POSITION_VALID) {
                app.hands[0] = Some(world * pose(g.pose));
            }
        }
        app.hover = None;
        if let Ok(a) = aim_space.locate(&space, fs.predicted_display_time) {
            if a.location_flags.contains(xr::SpaceLocationFlags::POSITION_VALID) {
                let hand = world * pose(a.pose);
                let (o, d) = (hand.transform_point3(Vec3::ZERO), hand.transform_vector3(-Vec3::Z).normalize());
                let hit = app.m.knobs.iter().enumerate().filter(|(_, kn)| !kn.hidden).filter_map(|(k, kn)| {
                    let t = (kn.c - o).dot(d);
                    (t > 0.0 && (o + d * t - kn.c).length() < 1.5 * kn.r + 0.004).then_some((k, t))
                }).min_by(|a, b| a.1.total_cmp(&b.1));
                // The control PC takes the ray when it is nearer than any knob: trigger clicks its UI.
                let pc = app.m.pc_hit(o, d).filter(|p| hit.is_none_or(|h| p.1 < h.1));
                let p = select.state(&session, xr::Path::NULL).map(|s| s.current_state).unwrap_or(false);
                let edge = p && !last_sel;
                last_sel = p;
                app.pc_point(pc.map(|p| p.0), edge && pc.is_some());
                let hit = hit.filter(|_| pc.is_none());
                // Anything else under the beam: the room-light switch toggles (dim the room to see the phosphor).
                if edge && pc.is_none() && hit.is_none() {
                    let dy = app.dys(o);
                    if let Some((pi, _)) = app.m.pick(o, d, &dy, None) {
                        if app.m.parts[pi].name.starts_with("Room light") {
                            app.lights = if app.lights > 0.5 { 0.12 } else { 1.0 };
                        }
                    }
                }
                let len = pc.map(|p| p.1).or(hit.map(|h| h.1)).unwrap_or(2.0);
                app.hands[1] = Some(hand);
                app.hands[2] = Some(hand * Mat4::from_scale(Vec3::new(1.0, 1.0, len)));
                if let Some((k, _)) = hit {
                    app.hover = Some(Hit::Knob(k));
                    let s = turn.state(&session, xr::Path::NULL).map(|s| s.current_state).unwrap_or(xr::Vector2f { x: 0.0, y: 0.0 });
                    rep -= dt;
                    if (s.x.abs() > 0.6 || s.y.abs() > 0.6) && rep <= 0.0 {
                        let (pair, v) = if s.y.abs() >= s.x.abs() { (false, s.y) } else { (true, s.x) };
                        app.turn(k, pair, v.signum() as f64);
                        rep = 0.12;
                    }
                    if edge && app.m.knobs[k].def.toggle {
                        app.press(k);
                    }
                }
            }
        }
        let eye_c = head.transform_point3(Vec3::ZERO);
        let rows = app.rows(&app.dys(eye_c));
        let cdir = Vec2::new(eye_c.x, eye_c.z).normalize_or(Vec2::Y);

        let mut layer = vec![];
        for (i, (sc, imgs)) in eyes.iter_mut().enumerate() {
            let idx = sc.acquire_image().map_err(|x| e(&x))?;
            sc.wait_image(xr::Duration::INFINITE).map_err(|x| e(&x))?;
            let eye = world * pose(views[i].pose);
            let g = app.globals(proj(views[i].fov) * eye.inverse(), eye.transform_point3(Vec3::ZERO), cdir);
            app.gpu.render(&dev, &queue, [w, h], &g, &rows, Some(&imgs[idx as usize]), i == 0);
            if i == 0 && frames == 6 {
                if let Some(p) = &shot {
                    app.gpu.render(&dev, &queue, [w, h], &g, &rows, None, false);
                    let _ = std::fs::write(p, app.gpu.read_ppm(&dev, &queue));
                }
            }
            sc.release_image().map_err(|x| e(&x))?;
            layer.push(xr::CompositionLayerProjectionView::new().pose(views[i].pose).fov(views[i].fov).sub_image(xr::SwapchainSubImage::new().swapchain(sc).image_array_index(0).image_rect(xr::Rect2Di { offset: xr::Offset2Di { x: 0, y: 0 }, extent: xr::Extent2Di { width: w as i32, height: h as i32 } })));
        }
        stream.end(fs.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[&xr::CompositionLayerProjection::new().space(&space).views(&layer)]).map_err(|x| e(&x))?;
        frames += 1;
        if frames % 30 == 1 {
            eprintln!("tem-view: frame {frames}, {:.1} ms", dt * 1e3);
        }
        if shot.is_some() && frames > 7 {
            return Ok(());
        }
    }
}
