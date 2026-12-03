struct Uniforms { matrix: mat4x4<f32>, color: vec4<f32>, options: vec4<f32> }
@group(0) @binding(0) var<uniform> u: Uniforms;
struct Out { @builtin(position) clip: vec4<f32>, @location(0) world: vec3<f32>, @location(1) bary: vec3<f32> }
@vertex fn vs_main(@location(0) p: vec3<f32>, @builtin(vertex_index) i: u32) -> Out {
    var out: Out;
    out.clip = u.matrix * vec4<f32>(p, 1.0);
    out.world = p;
    var bary = vec3<f32>(0.0);
    bary[i % 3u] = 1.0;
    out.bary = bary;
    return out;
}
@fragment fn fs_main(in: Out, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let n = normalize(cross(dpdx(in.world), dpdy(in.world)));
    let width = fwidth(in.bary);
    if in.world.z > u.options.y { discard; }
    let light = 0.3 + 0.5*abs(dot(n, normalize(vec3<f32>(0.4,-0.6,1.0)))) + 0.2*abs(dot(n,normalize(vec3<f32>(-1.0,0.1,0.3))));
    var base = u.color.rgb;
    if !front { base = mix(base,vec3<f32>(0.66,0.43,0.34),0.48); }
    var color = base*light;
    if u.options.x > 0.5 {
        let edge = smoothstep(vec3<f32>(0.0),width*1.1,in.bary);
        color = mix(vec3<f32>(0.045,0.065,0.085),color,min(min(edge.x,edge.y),edge.z));
    }
    return vec4<f32>(color,1.0);
}
