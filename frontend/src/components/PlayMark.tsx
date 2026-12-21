/** A small filled play triangle in the text colour; the mono face lacks a glyph that draws one. */
export function PlayMark() {
    return (
        <svg
            className="inline-block h-[0.8em] w-[0.8em] align-baseline"
            viewBox="0 0 10 10"
            aria-hidden="true"
        >
            <path d="M1.5 0.5 L9 5 L1.5 9.5 Z" fill="currentColor" />
        </svg>
    );
}
