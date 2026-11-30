/* A faceted ice crystal rendered with raw WebGL: real refraction through a convex polyhedron,
 * with a different refractive index per colour channel (chromatic dispersion), Fresnel reflection
 * and total internal reflection. The headline behind it is drawn into a texture, so the crystal
 * bends the actual text. No 3D library, no models, no image files. */

const VERT = `#version 300 es
in vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float;
out vec4 o;
uniform vec2 uRes; uniform float uTime; uniform mat3 uRot; uniform sampler2D uText;
uniform vec3 uN[18]; uniform float uD[18]; uniform float uHeat; uniform float uTexAspect;
const int N = 18;
const vec3 C = vec3(0.0, 0.1, 0.0);
const float PLANE_Z = -1.4;
const float TEXT_W = 6.3;
const vec3 ICE = vec3(0.95, 0.95, 0.91);
const vec3 LIME = vec3(0.78, 0.94, 0.19);

float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 spectrum(float h){ return clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0); }

vec3 env(vec3 d){
  float y = d.y * 0.5 + 0.5;
  vec3 c = mix(vec3(0.05, 0.07, 0.065), vec3(0.42, 0.40, 0.34), smoothstep(0.2, 1.0, y + 0.2 * d.x));
  c += LIME * pow(max(dot(d, normalize(vec3(-0.7, 0.35, 0.6))), 0.0), 14.0) * (0.4 + 0.8 * uHeat);
  c += vec3(1.0) * pow(max(dot(d, normalize(vec3(0.6, 0.8, 0.4))), 0.0), 50.0);
  c += spectrum(fract(atan(d.z, d.x) / 6.2832 + uTime * 0.02)) * pow(max(d.y, 0.0), 6.0) * 0.25;
  return c * 0.6;
}
// headline colour where a ray hits the text plane ("Ice" in red channel, "Frog" in green channel of the texture)
vec3 textAt(vec3 P, vec3 D){
  float t = (PLANE_Z - P.z) / D.z;
  if (t < 0.0) return vec3(0.0);
  vec2 q = P.xy + D.xy * t;
  vec2 uv = vec2(q.x / TEXT_W + 0.5, 0.5 - q.y / (TEXT_W / uTexAspect));
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
  vec2 m = texture(uText, uv).rg;
  return ICE * m.r + LIME * m.g;
}
bool enter(vec3 p, vec3 d, out float tN, out vec3 nN){
  tN = -1e9; float tF = 1e9; nN = vec3(0.0);
  for (int i = 0; i < N; i++){
    float den = dot(uN[i], d), dist = uD[i] - dot(uN[i], p);
    if (abs(den) < 1e-6){ if (dist < 0.0) return false; continue; }
    float t = dist / den;
    if (den < 0.0){ if (t > tN){ tN = t; nN = uN[i]; } } else { tF = min(tF, t); }
  }
  return tN < tF && tF > 0.0;
}
float leave(vec3 p, vec3 d, out vec3 nX){
  float tX = 1e9; nX = vec3(0.0, 1.0, 0.0);
  for (int i = 0; i < N; i++){
    float den = dot(uN[i], d);
    if (den > 1e-6){ float t = (uD[i] - dot(uN[i], p)) / den; if (t < tX){ tX = t; nX = uN[i]; } }
  }
  return tX;
}
float channel(vec3 p, vec3 d, vec3 n, float ior, int ch){
  vec3 d1 = refract(d, n, 1.0 / ior);
  vec3 q = p; float len = 0.0;
  for (int b = 0; b < 4; b++){
    vec3 nx; float t = leave(q + d1 * 1e-4, d1, nx);
    q += d1 * t; len += t;
    vec3 d2 = refract(d1, -nx, ior);
    if (dot(d2, d2) > 0.0){
      vec3 W = uRot * d2, P = uRot * q + C;
      vec3 c = env(W) + textAt(P, W) * 1.15;
      return (ch == 0 ? c.r : ch == 1 ? c.g : c.b) * exp(-len * 0.08);
    }
    d1 = reflect(d1, -nx);
  }
  return 0.03;
}
void main(){
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;
  vec3 ro = vec3(0.0, 0.0, 4.2), rd = normalize(vec3(uv, -1.55));
  float t = uTime;
  // ---- background: dark room, spectral rays fanning out of the crystal, caustics, ice dust
  vec2 cuv = uv - vec2(0.0, 0.02);
  float ang = atan(cuv.y, cuv.x), r = length(cuv);
  vec3 bg = vec3(0.035, 0.042, 0.04);
  float rays = pow(0.5 + 0.5 * sin(ang * 14.0 + t * 0.25), 30.0) + 0.7 * pow(0.5 + 0.5 * sin(ang * 7.0 - t * 0.17 + 1.3), 40.0);
  bg += mix(vec3(0.6), spectrum(fract(ang / 6.2832 + t * 0.015)), 0.65) * rays * smoothstep(1.4, 0.2, r) * smoothstep(0.15, 0.35, r) * (0.035 + 0.09 * uHeat);
  bg += LIME * 0.05 * smoothstep(0.75, 0.0, r) * (0.5 + uHeat);
  // caustic pool of light under the crystal
  vec2 fl = (uv - vec2(0.03, -0.43)) * vec2(1.0, 3.2);
  float pool = smoothstep(0.55, 0.0, length(fl));
  float caus = pow(0.5 + 0.5 * sin(fl.x * 30.0 + sin(fl.y * 17.0 + t) * 2.0 + t * 0.8) * sin(fl.y * 23.0 - t * 0.6), 3.0);
  bg += spectrum(fract(fl.x * 1.4 + 0.3)) * pool * (0.03 + 0.16 * caus) * (0.6 + 0.6 * uHeat);
  // fine grid
  vec2 g = abs(fract(uv * 9.0) - 0.5);
  bg += vec3(0.018) * (1.0 - smoothstep(0.0, 0.018, min(g.x, g.y)));
  // drifting ice dust
  for (int k = 0; k < 3; k++){
    float sc = 14.0 + float(k) * 11.0;
    vec2 p = uv * sc + vec2(t * 0.05 * float(k + 1), -t * (0.18 + 0.08 * float(k)));
    vec2 id = floor(p), f = fract(p) - 0.5;
    float h = hash(id + float(k) * 7.1);
    if (h > 0.86){
      vec2 off = vec2(hash(id + 3.1), hash(id + 5.7)) - 0.5;
      float s = smoothstep(0.08, 0.0, length(f - off * 0.6)) * (0.5 + 0.5 * sin(t * 2.0 + h * 40.0));
      bg += mix(vec3(0.8, 0.9, 1.0), spectrum(h * 3.0), 0.4) * s * 0.55;
    }
  }
  // the headline, seen directly
  bg += textAt(ro, rd);
  bg *= 1.0 - 0.32 * dot(uv, uv);
  // ---- the crystal
  mat3 iR = transpose(uRot);
  vec3 p = iR * (ro - C), d = iR * rd;
  float tN; vec3 n;
  vec3 col = bg;
  if (enter(p, d, tN, n)){
    vec3 q = p + d * tN;
    vec3 refr = vec3(channel(q, d, n, 1.36, 0), channel(q, d, n, 1.41, 1), channel(q, d, n, 1.47, 2));
    // the headline straight through the glass stays readable; the refracted, dispersed copy sits on top
    vec3 straight = textAt(ro, rd) * vec3(0.86, 0.97, 1.06);
    refr = straight * 0.8 + refr * 0.5;
    vec3 nW = uRot * n;
    float fres = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, nW), 0.0), 5.0);
    vec3 refl = env(reflect(rd, nW)) * 1.4;
    float edge = 1e9;
    for (int i = 0; i < N; i++){ float s = uD[i] - dot(uN[i], q); if (s > 1e-4) edge = min(edge, s); }
    float line = 1.0 - smoothstep(0.0, 0.016, edge);
    col = mix(refr, refl, fres) + vec3(0.92, 0.97, 0.88) * line * 0.35;
    col += spectrum(fract(dot(nW, vec3(0.6, 0.3, 0.2)) * 1.5 + t * 0.03)) * line * 0.25;
    col += LIME * 0.06 * uHeat;
  }
  col += (hash(gl_FragCoord.xy + fract(t)) - 0.5) * 0.025;   // film grain
  o = vec4(pow(max(col, 0.0), vec3(0.92)), 1.0);
}`;

function gemPlanes(seed = 7) {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const n = [], d = [];
  const count = 18, golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (i / (count - 1)) * 2;
    const r = Math.sqrt(1 - y * y), th = golden * i + rnd() * 0.5;
    let v = [Math.cos(th) * r + (rnd() - 0.5) * 0.25, y * 1.15, Math.sin(th) * r + (rnd() - 0.5) * 0.25];
    const len = Math.hypot(...v); v = v.map((x) => x / len);
    n.push(...v); d.push(0.56 + rnd() * 0.1);
  }
  return { n: new Float32Array(n), d: new Float32Array(d) };
}

function rot(ax, ay, az) {
  const [cx, sx, cy, sy, cz, sz] = [Math.cos(ax), Math.sin(ax), Math.cos(ay), Math.sin(ay), Math.cos(az), Math.sin(az)];
  // R = Ry * Rx * Rz, column-major for WebGL
  const m = [
    cy * cz + sy * sx * sz, cx * sz, -sy * cz + cy * sx * sz,
    -cy * sz + sy * sx * cz, cx * cz, sy * sz + cy * sx * cz,
    sy * cx, -sx, cy * cx,
  ];
  return new Float32Array(m);
}

function textTexture(gl, text, font) {
  const c = document.createElement("canvas");
  c.width = 3000; c.height = 760;
  const g = c.getContext("2d");
  g.fillStyle = "#000"; g.fillRect(0, 0, c.width, c.height);
  g.textBaseline = "middle";
  g.font = `400 600px ${font}`;
  const [a, b] = [text.slice(0, 3), text.slice(3)];
  const wa = g.measureText(a).width, wb = g.measureText(b).width, x0 = (c.width - wa - wb) / 2;
  g.globalCompositeOperation = "lighter";
  g.fillStyle = "#f00"; g.fillText(a, x0, c.height / 2 + 30);
  g.fillStyle = "#0f0"; g.fillText(b, x0 + wa, c.height / 2 + 30);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return { tex, aspect: c.width / c.height };
}

/** Start the crystal on a canvas. getLive() returns {spin, heat} each frame (from the real GPU). */
export function startCrystal(canvas, { text = "IceFrog", font = 'Georgia, "Times New Roman", serif', getLive } = {}) {
  const gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: false });
  if (!gl) return null;
  const sh = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const U = (n) => gl.getUniformLocation(prog, n);
  const planes = gemPlanes();
  gl.uniform3fv(U("uN"), planes.n);
  gl.uniform1fv(U("uD"), planes.d);
  const { aspect } = textTexture(gl, text, font);
  gl.uniform1i(U("uText"), 0);
  gl.uniform1f(U("uTexAspect"), aspect);

  const mouse = { x: 0, y: 0, sx: 0, sy: 0 };
  const onMove = (e) => {
    const r = canvas.getBoundingClientRect();
    mouse.x = ((e.clientX - r.left) / r.width - 0.5) * 2;
    mouse.y = ((e.clientY - r.top) / r.height - 0.5) * 2;
  };
  window.addEventListener("pointermove", onMove);
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let raf, angle = 0, last = performance.now(), heatS = 0;
  const frame = (now) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    const live = (getLive && getLive()) || {};
    const spin = reduce ? 0.04 : 0.12 + 0.55 * (live.spin || 0);
    heatS += ((live.heat || 0) - heatS) * Math.min(1, dt * 2);
    angle += dt * spin;
    mouse.sx += (mouse.x - mouse.sx) * Math.min(1, dt * 3);
    mouse.sy += (mouse.y - mouse.sy) * Math.min(1, dt * 3);
    gl.uniformMatrix3fv(U("uRot"), false, rot(0.35 + mouse.sy * 0.35, angle + mouse.sx * 0.6, 0.18 * Math.sin(angle * 0.7)));
    gl.uniform2f(U("uRes"), w, h);
    gl.uniform1f(U("uTime"), now / 1000);
    gl.uniform1f(U("uHeat"), heatS);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    raf = requestAnimationFrame(frame);
  };
  raf = requestAnimationFrame(frame);
  return () => { cancelAnimationFrame(raf); window.removeEventListener("pointermove", onMove); };
}
