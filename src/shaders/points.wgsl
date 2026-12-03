struct Uniforms {
    matrix: mat4x4<f32>,
    // xyz = plane normal (display space), w = plane constant
    plane: vec4<f32>,
    // x = point size (px), y = preview on (1/0), z = keep positive side (1) or negative (0), w unused
    options: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) side: f32,
}

@vertex fn vs_main(@location(0) p: vec3<f32>) -> Out {
    var out: Out;
    out.clip = u.matrix * vec4<f32>(p, 1.0);
    out.world = p;
    out.side = dot(u.plane.xyz, p) - u.plane.w;
    return out;
}

@fragment fn fs_main(in: Out) -> @location(0) vec4<f32> {
    // Keep = accent teal, remove = amber (matches app palette).
    let keep_color = vec3<f32>(0.40, 0.86, 0.73);
    let remove_color = vec3<f32>(0.97, 0.73, 0.39);
    let base_color = vec3<f32>(0.55, 0.62, 0.70);
    var color = base_color;
    if u.options.y > 0.5 {
        let keep_positive = u.options.z > 0.5;
        // Small epsilon in display space (~matches CPU on-plane keep band).
        let eps = 1e-5;
        let is_keep = select(in.side <= eps, in.side >= -eps, keep_positive);
        color = select(remove_color, keep_color, is_keep);
    }
    let light = 0.55 + 0.45 * abs(dot(normalize(in.world + vec3<f32>(0.2, 0.1, 1.0)), vec3<f32>(0.3, -0.4, 0.85)));
    return vec4<f32>(color * light, 1.0);
}
