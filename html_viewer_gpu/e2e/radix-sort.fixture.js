import { createRadixSorter } from "./viewer.js";

const storageUsage =
  GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

const readBuffer = async (device, buffer, size) => {
  const staging = device.createBuffer({
    size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const values = new Uint32Array(staging.getMappedRange()).slice();
  staging.unmap();
  staging.destroy();
  return values;
};

window.runSortTest = async (count) => {
  const adapter =
    (await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    })) ?? (await navigator.gpu.requestAdapter());
  if (!adapter) throw new Error("WebGPU adapter is unavailable");
  const device = await adapter.requestDevice();
  const bytes = count * Uint32Array.BYTES_PER_ELEMENT;
  const keys = new Uint32Array(count);
  const values = new Uint32Array(count);
  let state = 0x12345678;
  for (let index = 0; index < count; index += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    keys[index] = state >>> 8;
    values[index] = index;
  }

  const keysA = device.createBuffer({ size: bytes, usage: storageUsage });
  const valuesA = device.createBuffer({ size: bytes, usage: storageUsage });
  const keysB = device.createBuffer({ size: bytes, usage: storageUsage });
  const valuesB = device.createBuffer({ size: bytes, usage: storageUsage });
  device.queue.writeBuffer(keysA, 0, keys);
  device.queue.writeBuffer(valuesA, 0, values);

  const sorter = createRadixSorter(device, count);
  const encoder = device.createCommandEncoder();
  sorter.encode(encoder, { keysA, valuesA, keysB, valuesB, count });
  device.queue.submit([encoder.finish()]);

  const [sortedKeys, sortedValues] = await Promise.all([
    readBuffer(device, keysA, bytes),
    readBuffer(device, valuesA, bytes),
  ]);
  const seen = new Uint8Array(count);
  let ordered = true;
  let paired = true;
  for (let index = 0; index < count; index += 1) {
    const value = sortedValues[index];
    ordered &&= index === 0 || sortedKeys[index - 1] <= sortedKeys[index];
    paired &&=
      value < count && !seen[value] && keys[value] === sortedKeys[index];
    seen[value] = 1;
  }

  sorter.destroy();
  keysA.destroy();
  valuesA.destroy();
  keysB.destroy();
  valuesB.destroy();
  device.destroy();
  return { ordered, paired };
};
