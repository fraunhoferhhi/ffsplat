// Minifies the source embedded in `shader` and `css` tagged templates (see
// src/shader-source.ts) so the source stays readable and the bundle does not
// carry its indentation and comments; Terser leaves template contents alone.

const isIdentifierPart = (character) => /[A-Za-z0-9_$]/.test(character);

const skipQuotedString = (source, start) => {
  const quote = source[start];
  let index = start + 1;
  while (index < source.length) {
    if (source[index] === "\\") {
      index += 2;
    } else if (source[index] === quote) {
      return index + 1;
    } else {
      index += 1;
    }
  }
  return source.length;
};

const skipJsExpression = (source, start) => {
  let depth = 1;
  let index = start;
  while (index < source.length) {
    const character = source[index];
    if (character === '"' || character === "'") {
      index = skipQuotedString(source, index);
    } else if (character === "`") {
      index = skipJsTemplate(source, index);
    } else if (character === "/" && source[index + 1] === "/") {
      index += 2;
      while (index < source.length && source[index] !== "\n") index += 1;
    } else if (character === "/" && source[index + 1] === "*") {
      index += 2;
      while (
        index < source.length &&
        !(source[index] === "*" && source[index + 1] === "/")
      ) {
        index += 1;
      }
      index = Math.min(index + 2, source.length);
    } else if (character === "{") {
      depth += 1;
      index += 1;
    } else if (character === "}") {
      depth -= 1;
      if (depth === 0) return index;
      index += 1;
    } else {
      index += 1;
    }
  }
  return source.length;
};

const skipJsTemplate = (source, start) => {
  let index = start + 1;
  while (index < source.length) {
    if (source[index] === "\\") {
      index += 2;
    } else if (source[index] === "`") {
      return index + 1;
    } else if (source[index] === "$" && source[index + 1] === "{") {
      const expressionEnd = skipJsExpression(source, index + 2);
      index = Math.min(expressionEnd + 1, source.length);
    } else {
      index += 1;
    }
  }
  return source.length;
};

const findTemplateTag = (source, start) => {
  let index = start;
  while (index < source.length) {
    const character = source[index];
    if (character === '"' || character === "'") {
      index = skipQuotedString(source, index);
      continue;
    }
    if (character === "`") {
      index = skipJsTemplate(source, index);
      continue;
    }
    if (character === "/" && source[index + 1] === "/") {
      index += 2;
      while (index < source.length && source[index] !== "\n") index += 1;
      continue;
    }
    if (character === "/" && source[index + 1] === "*") {
      index += 2;
      while (
        index < source.length &&
        !(source[index] === "*" && source[index + 1] === "/")
      ) {
        index += 1;
      }
      index = Math.min(index + 2, source.length);
      continue;
    }
    for (const tag of Object.keys(MINIFIERS)) {
      if (
        source.startsWith(tag, index) &&
        !isIdentifierPart(source[index - 1] ?? "") &&
        !isIdentifierPart(source[index + tag.length] ?? "")
      ) {
        let tagEnd = index + tag.length;
        while (/\s/.test(source[tagEnd] ?? "")) tagEnd += 1;
        if (source[tagEnd] === "`")
          return { tag, tagStart: index, templateStart: tagEnd };
      }
    }
    index += 1;
  }
  return null;
};

const parseShaderTemplate = (source, templateStart) => {
  const chunks = [];
  const expressions = [];
  let chunkStart = templateStart + 1;
  let index = chunkStart;
  while (index < source.length) {
    if (source[index] === "\\") {
      index += 2;
    } else if (source[index] === "`") {
      chunks.push(source.slice(chunkStart, index));
      return { end: index + 1, chunks, expressions };
    } else if (source[index] === "$" && source[index + 1] === "{") {
      chunks.push(source.slice(chunkStart, index));
      const expressionEnd = skipJsExpression(source, index + 2);
      expressions.push(source.slice(index + 2, expressionEnd));
      index = Math.min(expressionEnd + 1, source.length);
      chunkStart = index;
    } else {
      index += 1;
    }
  }
  return { end: source.length, chunks, expressions };
};

const stripComments = (source) => {
  let result = "";
  let index = 0;
  let quote = null;
  while (index < source.length) {
    const character = source[index];
    if (quote !== null) {
      result += character;
      if (character === "\\") {
        result += source[index + 1] ?? "";
        index += 2;
      } else {
        if (character === quote) quote = null;
        index += 1;
      }
    } else if (character === '"' || character === "'") {
      quote = character;
      result += character;
      index += 1;
    } else if (character === "/" && source[index + 1] === "/") {
      index += 2;
      while (index < source.length && source[index] !== "\n") index += 1;
    } else if (character === "/" && source[index + 1] === "*") {
      if (result.length > 0 && !/[\n \t]/.test(result.at(-1))) result += " ";
      index += 2;
      while (index < source.length) {
        if (source[index] === "\n") result += "\n";
        if (source[index] === "*" && source[index + 1] === "/") {
          index += 2;
          break;
        }
        index += 1;
      }
    } else {
      result += character;
      index += 1;
    }
  }
  return result;
};

const normalizeLine = (line) => {
  let result = "";
  let pendingSpace = false;
  let quote = null;
  let escaped = false;
  for (const character of line) {
    if (quote !== null) {
      result += character;
      if (escaped) escaped = false;
      else if (character === "\\") escaped = true;
      else if (character === quote) quote = null;
    } else if (character === '"' || character === "'") {
      if (pendingSpace && result.length > 0) result += " ";
      pendingSpace = false;
      quote = character;
      result += character;
    } else if (character === " " || character === "\t") {
      pendingSpace = true;
    } else {
      if (pendingSpace && result.length > 0) result += " ";
      pendingSpace = false;
      result += character;
    }
  }
  return result.trim();
};

export const minifyShaderSource = (source) =>
  stripComments(source)
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map(normalizeLine)
    .filter((line) => line.length > 0)
    .join("\n");

// CSS whitespace separates tokens in selectors (the descendant combinator) and
// in values (calc() operators, shorthand parts), so runs are collapsed to one
// space rather than dropped, except where the grammar makes the space
// meaningless: around braces, semicolons, child combinators and list commas,
// just inside parentheses, and after (never before: `.a :hover`) a colon. Commas inside parentheses keep
// their space, because a value holding var() or env() is kept as written until
// substitution, and the stylesheet should parse to exactly the same rules.
// Strings pass through untouched.
export const minifyCssSource = (source) => {
  let result = "";
  let pendingSpace = false;
  let depth = 0;
  let index = 0;
  while (index < source.length) {
    const character = source[index];
    if (character === "/" && source[index + 1] === "*") {
      const end = source.indexOf("*/", index + 2);
      index = end < 0 ? source.length : end + 2;
      continue;
    }
    if (/\s/.test(character)) {
      pendingSpace = true;
      index += 1;
      continue;
    }
    const tight = depth === 0 ? "{};,>" : "{};>";
    if (
      pendingSpace &&
      result.length > 0 &&
      !(tight + ")").includes(character) &&
      !(tight + ":(").includes(result.at(-1))
    )
      result += " ";
    pendingSpace = false;
    if (character === '"' || character === "'") {
      const end = skipQuotedString(source, index);
      result += source.slice(index, end);
      index = end;
      continue;
    }
    if (character === "(") depth += 1;
    if (character === ")") depth -= 1;
    if (character === "}" && result.at(-1) === ";")
      result = result.slice(0, -1);
    result += character;
    index += 1;
  }
  return result;
};

const MINIFIERS = { shader: minifyShaderSource, css: minifyCssSource };

const transformTaggedTemplate = (tag, tagStart, parsed) => {
  const markers = parsed.expressions.map(
    (_, index) => `__FFSPLAT_TEMPLATE_EXPR_${index}__`,
  );
  const markedSource = parsed.chunks.reduce(
    (result, chunk, index) => result + chunk + (markers[index] ?? ""),
    "",
  );
  const minified = MINIFIERS[tag](markedSource);
  let output = `${tag}\``;
  let offset = 0;
  for (const [index, expression] of parsed.expressions.entries()) {
    const marker = markers[index];
    const markerStart = minified.indexOf(marker, offset);
    if (markerStart < 0) {
      throw new Error(
        "Template expression marker was removed during minification",
      );
    }
    output += minified.slice(offset, markerStart);
    output += `\${${expression}}`;
    offset = markerStart + marker.length;
  }
  output += minified.slice(offset) + "`";
  return { start: tagStart, end: parsed.end, code: output };
};

export const transformShaderTemplates = (source) => {
  const edits = [];
  let searchStart = 0;
  while (true) {
    const found = findTemplateTag(source, searchStart);
    if (found === null) break;
    const parsed = parseShaderTemplate(source, found.templateStart);
    edits.push(transformTaggedTemplate(found.tag, found.tagStart, parsed));
    searchStart = parsed.end;
  }
  for (let index = edits.length - 1; index >= 0; index -= 1) {
    const edit = edits[index];
    source = source.slice(0, edit.start) + edit.code + source.slice(edit.end);
  }
  return source;
};

export const shaderSourcePlugin = () => ({
  name: "shader-source-transform",
  transform(source, id) {
    if (!id.endsWith(".ts") || id.endsWith(".d.ts")) return null;
    const transformed = transformShaderTemplates(source);
    return transformed === source ? null : { code: transformed, map: null };
  },
});
