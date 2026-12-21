/**
 * Move image bytes between the clipboard, a dropped file, typed text, and a port value.
 *
 * An action's image port carries raw bytes. A person has a file, a screenshot on the
 * clipboard, or a base64 string pasted from somewhere else, so these four readers accept each
 * of those forms and answer the one the port takes.
 *
 * Pure functions and promises over browser APIs, with no React, so `@/components/PortForm`
 * and `@/components/ImageBytes` share them.
 */

/** Bytes as a data URL a browser draws directly. */
export function toDataUrl(bytes: Uint8Array, mimetype = 'image/png'): string {
    let binary = '';
    for (const byte of bytes) binary += String.fromCharCode(byte);
    return `data:${mimetype};base64,${btoa(binary)}`;
}

/** One base64 payload as bytes. */
function fromBase64(base64: string): Uint8Array {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let at = 0; at < binary.length; at += 1) bytes[at] = binary.charCodeAt(at);
    return bytes;
}

/** The media type a byte prefix names, for bytes that arrived without one. */
function sniff(bytes: Uint8Array): string | null {
    if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50) return 'image/png';
    if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8) return 'image/jpeg';
    if (bytes.length >= 6 && bytes[0] === 0x47 && bytes[1] === 0x49) return 'image/gif';
    if (bytes.length >= 12 && bytes[8] === 0x57 && bytes[9] === 0x45) return 'image/webp';
    return null;
}
