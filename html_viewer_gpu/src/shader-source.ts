// Tags for embedded shader and CSS source. At runtime they are plain template
// concatenation; the build (shader-source-transform.mjs) minifies what they tag.
const concatenate = (
  strings: TemplateStringsArray,
  ...values: unknown[]
): string => {
  let result = strings[0];
  for (let index = 0; index < values.length; index += 1) {
    result += String(values[index]) + strings[index + 1];
  }
  return result;
};

export const shader = concatenate;
export const css = concatenate;
