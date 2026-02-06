"""
ACTS Wallpaper Generator — 3D Liquid Chrome Raymarcher
Renders a seamlessly looping 4K wallpaper video.
Liquid chrome metaballs with PBR metallic material, Fresnel reflections,
iridescence, volumetric glow, and smooth organic motion.
"""

import moderngl
import numpy as np
from PIL import Image
import subprocess
import sys
import os

# === CONFIG ===
WIDTH = 1920
HEIGHT = 1200
FPS = 30
DURATION = 20  # seconds — perfect loop
TOTAL_FRAMES = FPS * DURATION
OUTPUT_PATH = os.path.expanduser("~/media/images/wallpaper/wallpaper_generated.webm")

VERTEX_SHADER = """
#version 330
in vec2 in_pos;
out vec2 fragCoord;
void main() {
    fragCoord = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
precision highp float;

in vec2 fragCoord;
out vec4 fragColor;

uniform float u_time;
uniform vec2 u_resolution;

#define PI 3.14159265359
#define TAU 6.28318530718
#define MAX_STEPS 100
#define MAX_DIST 50.0
#define SURF_DIST 0.001
#define NUM_BALLS 7

// ============================================================
// Smooth minimum for organic metaball fusion
// ============================================================
float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// ============================================================
// Hash for grain
// ============================================================
float hash(vec2 p) {
    p = fract(p * vec2(443.897, 441.423));
    p += dot(p, p + 19.19);
    return fract(p.x * p.y);
}

// ============================================================
// Metaball positions — circular trajectories for perfect loop
// ============================================================
vec3 ballPos(int i, float t) {
    float phase = float(i) * TAU / float(NUM_BALLS);

    // Integer frequency multipliers for perfect TAU loop
    // Each ball uses different integer speeds for variety
    int speeds1[7] = int[7](1, 2, 1, 3, 2, 1, 3);
    int speeds2[7] = int[7](2, 1, 3, 1, 3, 2, 1);

    float s1 = float(speeds1[i]);
    float s2 = float(speeds2[i]);

    float r1 = 1.2 + float(i) * 0.15;
    float r2 = 0.8 + float(i % 3) * 0.2;

    float angle1 = t * s1 + phase;
    float angle2 = t * s2 + phase * 1.7;

    return vec3(
        r1 * cos(angle1) + 0.3 * sin(angle2),
        r2 * sin(angle1) * cos(angle2),
        0.6 * sin(angle2) + 0.4 * cos(angle1)
    );
}

float ballRadius(int i) {
    float sizes[7] = float[7](0.65, 0.50, 0.55, 0.40, 0.45, 0.35, 0.38);
    return sizes[i];
}

// ============================================================
// Scene SDF — metaballs with smooth union
// ============================================================
float sceneSDF(vec3 p, float t) {
    float d = MAX_DIST;
    float k = 0.8; // smoothness of fusion

    for (int i = 0; i < NUM_BALLS; i++) {
        vec3 bp = ballPos(i, t);
        float r = ballRadius(i);
        float sphere = length(p - bp) - r;
        d = smin(d, sphere, k);
    }

    return d;
}

// ============================================================
// Normal via central differences
// ============================================================
vec3 calcNormal(vec3 p, float t) {
    float e = 0.001;
    float d = sceneSDF(p, t);
    return normalize(vec3(
        sceneSDF(p + vec3(e, 0, 0), t) - sceneSDF(p - vec3(e, 0, 0), t),
        sceneSDF(p + vec3(0, e, 0), t) - sceneSDF(p - vec3(0, e, 0), t),
        sceneSDF(p + vec3(0, 0, e), t) - sceneSDF(p - vec3(0, 0, e), t)
    ));
}

// ============================================================
// Soft shadows
// ============================================================
float softShadow(vec3 ro, vec3 rd, float mint, float maxt, float k, float t) {
    float res = 1.0;
    float ph = 1e20;
    float tt = mint;
    for (int i = 0; i < 32; i++) {
        float h = sceneSDF(ro + rd * tt, t);
        if (h < 0.001) return 0.0;
        float y = h * h / (2.0 * ph);
        float d = sqrt(h * h - y * y);
        res = min(res, k * d / max(0.0, tt - y));
        ph = h;
        tt += h;
        if (tt > maxt) break;
    }
    return clamp(res, 0.0, 1.0);
}

// ============================================================
// Ambient occlusion
// ============================================================
float calcAO(vec3 p, vec3 n, float t) {
    float ao = 0.0;
    float scale = 1.0;
    for (int i = 0; i < 5; i++) {
        float dist = 0.02 + 0.12 * float(i);
        float d = sceneSDF(p + n * dist, t);
        ao += (dist - d) * scale;
        scale *= 0.5;
    }
    return clamp(1.0 - ao * 3.0, 0.0, 1.0);
}

// ============================================================
// Fresnel (Schlick approximation)
// ============================================================
float fresnel(float cosTheta, float F0) {
    return F0 + (1.0 - F0) * pow(1.0 - cosTheta, 5.0);
}

// ============================================================
// Environment map — fake HDR cubemap
// ============================================================
vec3 envMap(vec3 rd) {
    // Gradient sky with subtle color bands
    float y = rd.y * 0.5 + 0.5;
    vec3 sky = mix(vec3(0.01, 0.01, 0.02), vec3(0.03, 0.04, 0.08), y);

    // Bright studio-like light panels
    float panel1 = smoothstep(0.95, 1.0, dot(rd, normalize(vec3(1.0, 1.0, 0.5))));
    float panel2 = smoothstep(0.93, 1.0, dot(rd, normalize(vec3(-0.8, 0.6, -0.3))));
    float panel3 = smoothstep(0.96, 1.0, dot(rd, normalize(vec3(0.0, -0.8, 0.8))));

    sky += vec3(1.2, 1.1, 1.0) * panel1 * 3.0;
    sky += vec3(0.8, 0.9, 1.2) * panel2 * 2.5;
    sky += vec3(1.0, 0.8, 0.9) * panel3 * 2.0;

    // Subtle horizontal band for ground reflection
    float ground = exp(-8.0 * max(rd.y + 0.1, 0.0));
    sky += vec3(0.02, 0.02, 0.03) * ground;

    return sky;
}

// ============================================================
// Iridescence — thin-film interference approximation
// ============================================================
vec3 iridescence(float cosTheta, float thickness) {
    float d = thickness * cosTheta * 800.0;
    return vec3(
        0.5 + 0.5 * cos(TAU * (d / 650.0 + 0.0)),
        0.5 + 0.5 * cos(TAU * (d / 530.0 + 0.0)),
        0.5 + 0.5 * cos(TAU * (d / 460.0 + 0.0))
    );
}

// ============================================================
// Raymarching
// ============================================================
float rayMarch(vec3 ro, vec3 rd, float t) {
    float d = 0.0;
    for (int i = 0; i < MAX_STEPS; i++) {
        vec3 p = ro + rd * d;
        float ds = sceneSDF(p, t);
        if (ds < SURF_DIST) return d;
        if (d > MAX_DIST) break;
        d += ds;
    }
    return -1.0;
}

// ============================================================
// GGX distribution for specular
// ============================================================
float ggxDistribution(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// ============================================================
// Main shading
// ============================================================
vec3 shade(vec3 p, vec3 rd, vec3 n, float t) {
    vec3 v = -rd; // view direction
    float NdotV = max(dot(n, v), 0.0);

    // Material — liquid chrome
    vec3 baseColor = vec3(0.8, 0.82, 0.85); // silver-white
    float metallic = 0.95;
    float roughness = 0.08;
    float F0_val = 0.7; // high reflectance for chrome

    // Fresnel
    vec3 F0_color = mix(vec3(0.04), baseColor, metallic);
    vec3 F = F0_color + (vec3(1.0) - F0_color) * pow(1.0 - NdotV, 5.0);

    // Lights
    vec3 lightPos[3];
    vec3 lightCol[3];
    float lightInt[3];

    // Key light — warm white, upper right
    lightPos[0] = vec3(5.0, 6.0, 4.0);
    lightCol[0] = vec3(1.0, 0.95, 0.9);
    lightInt[0] = 2.5;

    // Fill light — cool blue, left
    lightPos[1] = vec3(-6.0, 3.0, 2.0);
    lightCol[1] = vec3(0.7, 0.8, 1.0);
    lightInt[1] = 1.5;

    // Rim light — magenta-ish, behind
    lightPos[2] = vec3(0.0, 2.0, -5.0);
    lightCol[2] = vec3(1.0, 0.7, 0.9);
    lightInt[2] = 1.8;

    // Ambient occlusion
    float ao = calcAO(p, n, t);

    // Accumulate lighting
    vec3 Lo = vec3(0.0);

    for (int i = 0; i < 3; i++) {
        vec3 l = normalize(lightPos[i] - p);
        vec3 h = normalize(v + l);

        float NdotL = max(dot(n, l), 0.0);
        float NdotH = max(dot(n, h), 0.0);
        float VdotH = max(dot(v, h), 0.0);

        // Distance attenuation
        float dist = length(lightPos[i] - p);
        float atten = lightInt[i] / (1.0 + 0.05 * dist * dist);

        // GGX specular
        float D = ggxDistribution(NdotH, roughness);

        // Simplified geometry term
        float G = NdotL * NdotV;
        G = G / (G + 0.01);

        // Specular
        vec3 spec = F * D * G / max(4.0 * NdotL * NdotV, 0.001);

        // Diffuse (very minimal for metallic)
        vec3 diff = (1.0 - F) * (1.0 - metallic) * baseColor / PI;

        // Soft shadow
        float shadow = softShadow(p + n * 0.01, l, 0.02, 10.0, 16.0, t);

        Lo += (diff + spec) * lightCol[i] * atten * NdotL * shadow;
    }

    // Environment reflection
    vec3 reflDir = reflect(rd, n);
    vec3 envColor = envMap(reflDir);

    // Blend reflection based on Fresnel
    vec3 reflection = envColor * F * 1.5;

    // Iridescence on glancing angles
    float iriStrength = pow(1.0 - NdotV, 3.0) * 0.4;
    vec3 iriColor = iridescence(NdotV, 0.5 + 0.3 * sin(t));

    // Combine
    vec3 color = Lo * ao + reflection * ao;
    color += iriColor * iriStrength;

    return color;
}

// ============================================================
// Volumetric glow — proximity-based
// ============================================================
vec3 volumetricGlow(vec3 ro, vec3 rd, float hitDist, float t) {
    vec3 glow = vec3(0.0);
    int steps = 40;
    float stepSize = min(hitDist > 0.0 ? hitDist : MAX_DIST, 15.0) / float(steps);

    for (int i = 0; i < 40; i++) {
        float d = float(i) * stepSize + stepSize * 0.5;
        vec3 p = ro + rd * d;
        float sd = sceneSDF(p, t);

        // Glow intensity based on proximity to surface
        float g = exp(-sd * 4.0) * 0.015;
        // Subtle chromatic glow
        vec3 glowCol = mix(
            vec3(0.3, 0.4, 0.6),
            vec3(0.5, 0.35, 0.5),
            0.5 + 0.5 * sin(sd * 10.0 + t)
        );
        glow += glowCol * g * stepSize;
    }

    return glow;
}

// ============================================================
// ACES tone mapping
// ============================================================
vec3 aces(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// ============================================================
// Main
// ============================================================
void main() {
    vec2 uv = (fragCoord * u_resolution - 0.5 * u_resolution) / u_resolution.y;
    float t = u_time;

    // Camera setup — slowly orbiting (integer freq for loop)
    float camAngle = t * 1.0;
    float camRadius = 5.5;
    float camHeight = 1.5 + 0.5 * sin(t);
    vec3 ro = vec3(
        camRadius * cos(camAngle),
        camHeight,
        camRadius * sin(camAngle)
    );
    vec3 target = vec3(0.0, 0.0, 0.0);

    // Camera matrix
    vec3 fwd = normalize(target - ro);
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);

    // Ray direction
    float fov = 1.8;
    vec3 rd = normalize(fwd * fov + right * uv.x + up * uv.y);

    // Raymarch
    float d = rayMarch(ro, rd, t);

    vec3 color = vec3(0.0);

    if (d > 0.0) {
        vec3 p = ro + rd * d;
        vec3 n = calcNormal(p, t);
        color = shade(p, rd, n, t);
    } else {
        // Background — deep dark with subtle gradient
        color = envMap(rd) * 0.3;
    }

    // Volumetric glow
    vec3 glow = volumetricGlow(ro, rd, d, t);
    color += glow;

    // Bloom approximation — boost highlights
    vec3 bloom = max(color - vec3(0.8), vec3(0.0));
    color += bloom * 0.5;

    // ACES tone mapping
    color = aces(color * 1.2);

    // Gamma correction
    color = pow(color, vec3(1.0 / 2.2));

    // Vignette
    vec2 vigUV = fragCoord - 0.5;
    float vig = 1.0 - dot(vigUV, vigUV) * 0.8;
    vig = clamp(vig, 0.0, 1.0);
    color *= vig;

    // Subtle film grain
    float grain = (hash(fragCoord * u_resolution + t * 137.0) - 0.5) * 0.02;
    color += grain;

    color = clamp(color, 0.0, 1.0);
    fragColor = vec4(color, 1.0);
}
"""


def render():
    # Create offscreen OpenGL context
    ctx = moderngl.create_standalone_context(backend="egl")

    prog = ctx.program(
        vertex_shader=VERTEX_SHADER,
        fragment_shader=FRAGMENT_SHADER,
    )

    # Fullscreen quad
    vertices = np.array([
        -1.0, -1.0,
         1.0, -1.0,
        -1.0,  1.0,
         1.0,  1.0,
    ], dtype="f4")

    vbo = ctx.buffer(vertices)
    vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

    # Framebuffer
    fbo = ctx.framebuffer(
        color_attachments=[ctx.texture((WIDTH, HEIGHT), 4)]
    )

    prog["u_resolution"].value = (float(WIDTH), float(HEIGHT))

    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    # Start ffmpeg pipe — high quality VP9
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-pix_fmt", "rgba",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libvpx-vp9",
        "-b:v", "0",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-an",
        OUTPUT_PATH,
    ]

    pipe = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    print(f"Rendering {TOTAL_FRAMES} frames at {WIDTH}x{HEIGHT}...")
    print(f"Duration: {DURATION}s @ {FPS}fps")
    print(f"Output: {OUTPUT_PATH}")
    print()

    for frame in range(TOTAL_FRAMES):
        # Perfect loop: map frame to 2*pi cycle
        t_norm = frame / TOTAL_FRAMES  # 0 to 1
        time_val = t_norm * 2.0 * np.pi

        prog["u_time"].value = float(time_val)

        fbo.use()
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        vao.render(moderngl.TRIANGLE_STRIP)

        # Read pixels
        data = fbo.color_attachments[0].read()

        # Flip vertically (OpenGL has origin at bottom-left)
        img = Image.frombytes("RGBA", (WIDTH, HEIGHT), data)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

        pipe.stdin.write(img.tobytes())

        # Progress
        pct = (frame + 1) / TOTAL_FRAMES * 100
        bar = "█" * int(pct // 2) + "░" * (50 - int(pct // 2))
        print(f"\r  [{bar}] {pct:5.1f}% ({frame+1}/{TOTAL_FRAMES})", end="", flush=True)

    pipe.stdin.close()
    pipe.wait()

    print(f"\n\nDone! Saved to {OUTPUT_PATH}")
    print(f"File size: {os.path.getsize(OUTPUT_PATH) / (1024*1024):.1f} MB")


if __name__ == "__main__":
    render()
