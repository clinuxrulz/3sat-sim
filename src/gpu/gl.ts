export type StorageMode = "float32" | "packed16";

export type RenderTarget = {
  texture: WebGLTexture;
  framebuffer: WebGLFramebuffer;
  width: number;
  height: number;
};

export type ProgramInfo = {
  program: WebGLProgram;
  uniforms: Map<string, WebGLUniformLocation>;
};

export function createGL(canvas: HTMLCanvasElement): {
  gl: WebGL2RenderingContext;
  floatTargets: boolean;
} {
  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: false,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: false,
  });

  if (!gl) throw new Error("WebGL 2 is not available on this canvas.");

  const floatTargets = gl.getExtension("EXT_color_buffer_float") !== null;
  return { gl, floatTargets };
}

function compileShader(gl: WebGL2RenderingContext, source: string, type: number): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("Could not create a WebGL shader.");
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) ?? "unknown shader error";
    gl.deleteShader(shader);
    throw new Error(`Shader compile failed:\n${log}\n\n${numbered(source)}`);
  }
  return shader;
}

export function compileProgram(
  gl: WebGL2RenderingContext,
  vertexSource: string,
  fragmentSource: string,
): ProgramInfo {
  const vertex = compileShader(gl, vertexSource, gl.VERTEX_SHADER);
  const fragment = compileShader(gl, fragmentSource, gl.FRAGMENT_SHADER);
  const program = gl.createProgram();
  if (!program) throw new Error("Could not create a WebGL program.");
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) ?? "unknown link error";
    gl.deleteProgram(program);
    throw new Error(`Program link failed:\n${log}`);
  }

  const uniforms = new Map<string, WebGLUniformLocation>();
  const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) as number;
  for (let i = 0; i < count; i++) {
    const info = gl.getActiveUniform(program, i);
    if (!info) continue;
    const name = info.name.replace(/\[0\]$/, "");
    const location = gl.getUniformLocation(program, info.name);
    if (location) uniforms.set(name, location);
  }

  return { program, uniforms };
}

export function createTarget(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
  mode: StorageMode,
  data: Float32Array | Uint8Array | null = null,
): RenderTarget {
  const float = mode === "float32";
  const texture = gl.createTexture();
  if (!texture) throw new Error("Could not create a WebGL texture.");

  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    float ? gl.RGBA32F : gl.RGBA8,
    width,
    height,
    0,
    gl.RGBA,
    float ? gl.FLOAT : gl.UNSIGNED_BYTE,
    data,
  );
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_2D, null);

  const framebuffer = gl.createFramebuffer();
  if (!framebuffer) throw new Error("Could not create a WebGL framebuffer.");
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);

  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteFramebuffer(framebuffer);
    gl.deleteTexture(texture);
    throw new Error(
      `Render target with ${mode} is incomplete (0x${status.toString(16)}). ` +
        "The device may not support this format.",
    );
  }

  return { texture, framebuffer, width, height };
}

export function createFloatDataTexture(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
  data: Float32Array,
): WebGLTexture {
  const texture = gl.createTexture();
  if (!texture) throw new Error("Could not create a data texture.");
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return texture;
}

export function updateFloatDataTexture(
  gl: WebGL2RenderingContext,
  texture: WebGLTexture,
  width: number,
  height: number,
  data: Float32Array,
): void {
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
}

export function updateTarget(
  gl: WebGL2RenderingContext,
  target: RenderTarget,
  mode: StorageMode,
  data: Float32Array | Uint8Array,
): void {
  gl.bindTexture(gl.TEXTURE_2D, target.texture);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texSubImage2D(
    gl.TEXTURE_2D,
    0,
    0,
    0,
    target.width,
    target.height,
    gl.RGBA,
    mode === "float32" ? gl.FLOAT : gl.UNSIGNED_BYTE,
    data,
  );
  gl.bindTexture(gl.TEXTURE_2D, null);
}

export function deleteTarget(gl: WebGL2RenderingContext, target: RenderTarget): void {
  gl.deleteFramebuffer(target.framebuffer);
  gl.deleteTexture(target.texture);
}

export function bindTexture(
  gl: WebGL2RenderingContext,
  unit: number,
  texture: WebGLTexture | null,
): void {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, texture);
}

export function uniform1f(
  gl: WebGL2RenderingContext,
  info: ProgramInfo,
  name: string,
  value: number,
): void {
  const location = info.uniforms.get(name);
  if (location) gl.uniform1f(location, value);
}

export function uniform2f(
  gl: WebGL2RenderingContext,
  info: ProgramInfo,
  name: string,
  x: number,
  y: number,
): void {
  const location = info.uniforms.get(name);
  if (location) gl.uniform2f(location, x, y);
}

export function uniform3f(
  gl: WebGL2RenderingContext,
  info: ProgramInfo,
  name: string,
  x: number,
  y: number,
  z: number,
): void {
  const location = info.uniforms.get(name);
  if (location) gl.uniform3f(location, x, y, z);
}

export function uniform1i(
  gl: WebGL2RenderingContext,
  info: ProgramInfo,
  name: string,
  value: number,
): void {
  const location = info.uniforms.get(name);
  if (location) gl.uniform1i(location, value);
}

function numbered(source: string): string {
  return source
    .split("\n")
    .map((line, index) => `${String(index + 1).padStart(3, " ")} | ${line}`)
    .join("\n");
}
