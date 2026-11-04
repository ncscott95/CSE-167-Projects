StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;
StructuredBuffer<float2> vertex_uvs;
uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix; // inverse transpose of the top-left 3x3 above
uniform float3 light_dir;
uniform float3 light_color;
uniform float3 camera_position;
uniform float3 Ks;
uniform float exponent;
Texture2D<float4> Kd_texture;
SamplerState Kd_sampler;

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {
    VertexOutput output;
    // HW 2.7 TODO: implement
    output.position = mul(MVP, float4(vertices[vid], 1.0));
    output.world_position = mul(model_matrix, float4(vertices[vid], 1.0)).xyz;
    output.world_normal = normalize(mul(normal_matrix, vertex_normals[vid]));
    output.uv = vertex_uvs[vid];
    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    // HW 2.7 TODO: implement
    float3 Kd = Kd_texture.Sample(Kd_sampler, input.uv).rgb;
    float nl = dot(input.world_normal, light_dir);
    float3 cd = Kd * light_color * max(0, nl);
    float3 cs;
    float3 r = reflect(-light_dir, input.world_normal);
    if (nl > 0) {
        cs = Ks * light_color * pow(max(0, dot(r, normalize(camera_position - input.world_position))), exponent);
    } else {
        cs = 0;
    }
    float3 ca = 0.2 * Kd;
    float3 C = cd + cs + ca;
    return float4(C, 1.0);
}
