@group(0) @binding(0) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> metrics: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&metrics) { return; }
    let a = points[i*3u].xyz;
    let b = points[i*3u+1u].xyz;
    let c = points[i*3u+2u].xyz;
    let n = cross(b-a, c-a);
    metrics[i] = vec4<f32>(length(n)*0.5, dot(a, cross(b,c))/6.0, 0.0, 0.0);
}
