/** Render decision explanations as plain text. */
export function Thinking({text}: {text: string}) {
    const plain = text.replace(/\*{4,}/g, '\n\n').replace(/\*\*/g, '');
    return <p className="whitespace-pre-wrap text-muted">{plain || 'no explanation yet.'}</p>;
}
