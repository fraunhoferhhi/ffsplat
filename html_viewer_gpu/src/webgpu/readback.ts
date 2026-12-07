export interface ReadbackOptions {
  readonly size: number;
  readonly label?: string;
}

export const mapReadbackBuffer = async <T>(
  staging: GPUBuffer,
  read: (bytes: ArrayBuffer) => T,
): Promise<T> => {
  await staging.mapAsync(GPUMapMode.READ);
  try {
    return read(staging.getMappedRange());
  } finally {
    staging.unmap();
  }
};

export const readbackBuffer = async <T>(
  device: GPUDevice,
  options: ReadbackOptions,
  encode: (staging: GPUBuffer, encoder: GPUCommandEncoder) => void,
  read: (bytes: ArrayBuffer) => T,
): Promise<T> => {
  const staging = device.createBuffer({
    size: options.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    label: options.label,
  });
  try {
    const encoder = device.createCommandEncoder();
    encode(staging, encoder);
    device.queue.submit([encoder.finish()]);
    return await mapReadbackBuffer(staging, read);
  } finally {
    staging.destroy();
  }
};
