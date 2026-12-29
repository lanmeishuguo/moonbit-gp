///|
/// Maximum accepted raw input byte length (16 MiB) enforced fail-closed.
pub const MAX_INPUT_BYTES : Int32 = 16777216

///|
/// Strict pure-MoonBit decoder for UTF-8 (with optional BOM), UTF-16 LE BOM,
/// and UTF-16 BE BOM raw byte streams.
/// Fails closed on: size > MAX_INPUT_BYTES, UTF-32 BOM, invalid/overlong UTF-8,
/// lone UTF-16 surrogates, odd-length UTF-16 streams, and NUL bytes.
pub fn decode_text_bytes(raw : Bytes) -> Result[(String, String), GpError] {
  let len = raw.length()
  if len > MAX_INPUT_BYTES {
    return Err(
      EncodingError(
        "Input exceeds MAX_INPUT_BYTES (" +
        len.to_string() +
        " > " +
        MAX_INPUT_BYTES.to_string() +
        ")",
      ),
    )
  }
  if len == 0 {
    return Ok(("", "utf-8"))
  }
  // Reject UTF-32 BOM explicitly (FF FE 00 00 or 00 00 FE FF)
  if len >= 4 {
    let b0 = raw[0].to_int()
    let b1 = raw[1].to_int()
    let b2 = raw[2].to_int()
    let b3 = raw[3].to_int()
    if b0 == 0xFF && b1 == 0xFE && b2 == 0x00 && b3 == 0x00 {
      return Err(EncodingError("UTF-32 LE BOM is not supported"))
    }
    if b0 == 0x00 && b1 == 0x00 && b2 == 0xFE && b3 == 0xFF {
      return Err(EncodingError("UTF-32 BE BOM is not supported"))
    }
  }
  // Detect UTF-16 LE BOM (FF FE) or UTF-16 BE BOM (FE FF)
  if len >= 2 {
    let b0 = raw[0].to_int()
    let b1 = raw[1].to_int()
    if b0 == 0xFF && b1 == 0xFE {
      return decode_utf16_strict(raw, 2, true)
    }
    if b0 == 0xFE && b1 == 0xFF {
      return decode_utf16_strict(raw, 2, false)
    }
  }
  // Detect UTF-8 BOM (EF BB BF)
  if len >= 3 &&
    raw[0].to_int() == 0xEF &&
    raw[1].to_int() == 0xBB &&
    raw[2].to_int() == 0xBF {
    return decode_utf8_strict(raw, 3, "utf-8-bom")
  }
  decode_utf8_strict(raw, 0, "utf-8")
}

///|
fn decode_utf8_strict(
  raw : Bytes,
  start : Int32,
  encoding_name : String,
) -> Result[(String, String), GpError] {
  let len = raw.length()
  let sb = StringBuilder::StringBuilder(capacity=len - start)
  let mut i = start
  while i < len {
    let b0 = raw[i].to_int()
    if b0 == 0x00 {
      return Err(
        EncodingError(
          "NUL byte (0x00) rejected at byte offset " + i.to_string(),
        ),
      )
    }
    if b0 < 0x80 {
      match b0.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            EncodingError("Invalid ASCII byte at offset " + i.to_string()),
          )
      }
      i = i + 1
    } else if b0 >= 0xC2 && b0 <= 0xDF {
      if i + 1 >= len {
        return Err(
          EncodingError("Truncated 2-byte UTF-8 sequence at " + i.to_string()),
        )
      }
      let b1 = raw[i + 1].to_int()
      if (b1 & 0xC0) != 0x80 {
        return Err(
          EncodingError(
            "Invalid UTF-8 continuation byte at offset " + (i + 1).to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            EncodingError("Invalid Unicode scalar at offset " + i.to_string()),
          )
      }
      i = i + 2
    } else if b0 >= 0xE0 && b0 <= 0xEF {
      if i + 2 >= len {
        return Err(
          EncodingError("Truncated 3-byte UTF-8 sequence at " + i.to_string()),
        )
      }
      let b1 = raw[i + 1].to_int()
      let b2 = raw[i + 2].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
        return Err(
          EncodingError("Invalid 3-byte UTF-8 continuation at " + i.to_string()),
        )
      }
      if b0 == 0xE0 && b1 < 0xA0 {
        return Err(
          EncodingError("Overlong 3-byte UTF-8 sequence at " + i.to_string()),
        )
      }
      if b0 == 0xED && b1 >= 0xA0 {
        return Err(
          EncodingError(
            "UTF-16 surrogate code point in UTF-8 at " + i.to_string(),
          ),
        )
      }
      let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            EncodingError("Invalid Unicode scalar at offset " + i.to_string()),
          )
      }
      i = i + 3
    } else if b0 >= 0xF0 && b0 <= 0xF4 {
      if i + 3 >= len {
        return Err(
          EncodingError("Truncated 4-byte UTF-8 sequence at " + i.to_string()),
        )
      }
      let b1 = raw[i + 1].to_int()
      let b2 = raw[i + 2].to_int()
      let b3 = raw[i + 3].to_int()
      if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
        return Err(
          EncodingError("Invalid 4-byte UTF-8 continuation at " + i.to_string()),
        )
      }
      if b0 == 0xF0 && b1 < 0x90 {
        return Err(
          EncodingError("Overlong 4-byte UTF-8 sequence at " + i.to_string()),
        )
      }
      if b0 == 0xF4 && b1 >= 0x90 {
        return Err(
          EncodingError("UTF-8 code point exceeds U+10FFFF at " + i.to_string()),
        )
      }
      let cp = ((b0 & 0x07) << 18) |
        ((b1 & 0x3F) << 12) |
        ((b2 & 0x3F) << 6) |
        (b3 & 0x3F)
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            EncodingError("Invalid Unicode scalar at offset " + i.to_string()),
          )
      }
      i = i + 4
    } else {
      return Err(
        EncodingError(
          "Invalid or overlong UTF-8 lead byte 0x" +
          b0.to_string() +
          " at offset " +
          i.to_string(),
        ),
      )
    }
  }
  Ok((sb.to_string(), encoding_name))
}

///|
fn decode_utf16_strict(
  raw : Bytes,
  start : Int32,
  little_endian : Bool,
) -> Result[(String, String), GpError] {
  let len = raw.length()
  let payload = len - start
  if payload % 2 != 0 {
    return Err(
      EncodingError(
        "Truncated odd-length UTF-16 byte stream (" +
        payload.to_string() +
        " bytes after BOM)",
      ),
    )
  }
  let enc_name = if little_endian { "utf-16-le" } else { "utf-16-be" }
  let sb = StringBuilder::StringBuilder(capacity=payload / 2)
  let mut i = start
  while i < len {
    let u = if little_endian {
      raw[i].to_int() | (raw[i + 1].to_int() << 8)
    } else {
      (raw[i].to_int() << 8) | raw[i + 1].to_int()
    }
    if u == 0x0000 {
      return Err(
        EncodingError(
          "NUL code unit (U+0000) rejected in " +
          enc_name +
          " at byte offset " +
          i.to_string(),
        ),
      )
    }
    if u >= 0xD800 && u <= 0xDBFF {
      if i + 3 >= len {
        return Err(
          EncodingError(
            "Lone high surrogate at end of " +
            enc_name +
            " stream (offset " +
            i.to_string() +
            ")",
          ),
        )
      }
      let low = if little_endian {
        raw[i + 2].to_int() | (raw[i + 3].to_int() << 8)
      } else {
        (raw[i + 2].to_int() << 8) | raw[i + 3].to_int()
      }
      if low < 0xDC00 || low > 0xDFFF {
        return Err(
          EncodingError(
            "Unpaired high surrogate in " +
            enc_name +
            " at byte offset " +
            i.to_string(),
          ),
        )
      }
      let cp = 0x10000 + (((u - 0xD800) << 10) | (low - 0xDC00))
      match cp.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            EncodingError(
              "Invalid surrogate pair scalar in " +
              enc_name +
              " at offset " +
              i.to_string(),
            ),
          )
      }
      i = i + 4
    } else if u >= 0xDC00 && u <= 0xDFFF {
      return Err(
        EncodingError(
          "Lone low surrogate in " +
          enc_name +
          " at byte offset " +
          i.to_string(),
        ),
      )
    } else {
      match u.to_char() {
        Some(ch) => sb.write_char(ch)
        None =>
          return Err(
            EncodingError(
              "Invalid BMP code unit in " +
              enc_name +
              " at offset " +
              i.to_string(),
            ),
          )
      }
      i = i + 2
    }
  }
  Ok((sb.to_string(), enc_name))
}
