'use client';

/**
 * A text field that suggests as it is typed.
 *
 * The typed value is what the form uses: the list narrows it and never restricts it, so a
 * house or an episode the corpus has no row for can still be entered. Suggestions are matched
 * on substring, case-folded, with a prefix match sorted first.
 *
 * Every match is drawn, and the list scrolls within `max-h-64`.
 *
 * A caret sits at the right edge whenever `options` carries at least one entry, so a field
 * with a set behind it reads as more than a text box; clicking it opens the list and closes
 * it again. A field given no options renders none.
 *
 * Keyboard: ArrowDown and ArrowUp move through the list, Enter takes the highlighted
 * suggestion, Escape closes it. The list is a `listbox` addressed by
 * `aria-activedescendant`, so a screen reader follows the highlight without focus leaving the
 * input.
 */

import {useId, useMemo, useRef, useState} from 'react';

export function Combobox({
    label,
    value,
    onChange,
    options,
    placeholder,
    width = 'w-72',
    onPick,
    disabled = false,
    readOnly = false,
    stacked = false,
}: {
    label: string;
    value: string;
    onChange: (next: string) => void;
    options: string[];
    placeholder?: string;
    width?: string;
    /** Called after `onChange` when a suggestion is taken, rather than typed. */
    onPick?: (chosen: string) => void;
    disabled?: boolean;
    /** Prevent typing while keeping saved suggestions selectable. */
    readOnly?: boolean;
    /** Put the label above the field instead of beside it. */
    stacked?: boolean;
}) {
    const listId = useId();
    const [open, setOpen] = useState(false);
    const [filtering, setFiltering] = useState(false);
    const [active, setActive] = useState(0);
    const blurring = useRef<ReturnType<typeof setTimeout> | null>(null);
    const field = useRef<HTMLInputElement | null>(null);

    const matches = useMemo(
        () => rank(options, filtering ? value : ''),
        [filtering, options, value],
    );

    function take(chosen: string): void {
        onChange(chosen);
        onPick?.(chosen);
        setOpen(false);
        setActive(0);
    }

    function onKeyDown(event: React.KeyboardEvent<HTMLInputElement>): void {
        if (event.key === 'Escape') {
            setOpen(false);
            return;
        }
        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            event.preventDefault();
            if (!open) {
                setOpen(true);
                return;
            }
            if (matches.length === 0) return;
            const step = event.key === 'ArrowDown' ? 1 : -1;
            setActive((now) => (now + step + matches.length) % matches.length);
            return;
        }
        if (event.key === 'Enter' && open && matches.length > 0) {
            event.preventDefault();
            take(matches[Math.min(active, matches.length - 1)]);
        }
    }

    const showing = open && matches.length > 0;
    return (
        <label className={stacked ? 'block space-y-0.5' : 'flex items-center gap-2'}>
            <span className="ct">{label}</span>
            <span className={stacked ? 'relative block w-full' : 'relative'}>
                <input
                    ref={field}
                    className={`${width} border border-border bg-raised py-1 pl-2 pr-7 text-ink disabled:text-muted`}
                    role="combobox"
                    aria-expanded={showing}
                    aria-controls={listId}
                    aria-autocomplete="list"
                    aria-activedescendant={showing ? `${listId}-${active}` : undefined}
                    value={value}
                    placeholder={placeholder}
                    disabled={disabled}
                    readOnly={readOnly}
                    onChange={(event) => {
                        onChange(event.target.value);
                        setFiltering(true);
                        setOpen(true);
                        setActive(0);
                    }}
                    onFocus={() => {
                        setFiltering(false);
                        setOpen(true);
                    }}
                    onKeyDown={onKeyDown}
                    onBlur={() => {
                        // A click on a suggestion blurs the input before it lands, so the
                        // close waits one tick for the pointer.
                        blurring.current = setTimeout(() => setOpen(false), 120);
                    }}
                />
                {options.length > 0 ? (
                    <button
                        type="button"
                        tabIndex={-1}
                        aria-hidden="true"
                        disabled={disabled}
                        className="absolute right-0 top-0 flex h-full w-6 items-center justify-center text-dim disabled:text-border"
                        onMouseDown={(event) => {
                            // The press keeps focus on the input rather than moving it here.
                            event.preventDefault();
                            if (blurring.current !== null) clearTimeout(blurring.current);
                            setOpen(!open);
                            setFiltering(false);
                            setActive(0);
                            field.current?.focus();
                        }}
                    >
                        <svg width="9" height="6" viewBox="0 0 9 6">
                            <path
                                d={showing ? 'M1 4.5 L4.5 1 L8 4.5' : 'M1 1.5 L4.5 5 L8 1.5'}
                                fill="none"
                                stroke="currentColor"
                                strokeWidth="1.4"
                            />
                        </svg>
                    </button>
                ) : null}
                {showing ? (
                    <ul
                        id={listId}
                        role="listbox"
                        className="absolute left-0 top-full z-40 mt-1 max-h-64 w-max min-w-full overflow-y-auto border border-border bg-panel py-1"
                    >
                        {matches.map((option, index) => (
                            <li
                                key={option}
                                id={`${listId}-${index}`}
                                role="option"
                                aria-selected={index === active}
                                className={
                                    'cursor-pointer px-2 py-0.5 ' +
                                    (index === active ? 'bg-raised text-ink' : 'text-dim')
                                }
                                onMouseEnter={() => setActive(index)}
                                onMouseDown={(event) => {
                                    event.preventDefault();
                                    if (blurring.current !== null) clearTimeout(blurring.current);
                                    take(option);
                                }}
                            >
                                {option}
                            </li>
                        ))}
                    </ul>
                ) : null}
            </span>
        </label>
    );
}

/** Matching options, prefix matches first, each group keeping the source order. */
function rank(options: string[], typed: string): string[] {
    const needle = typed.trim().toLowerCase();
    if (needle === '') return options;
    const prefix: string[] = [];
    const inner: string[] = [];
    for (const option of options) {
        const folded = option.toLowerCase();
        if (folded.startsWith(needle)) prefix.push(option);
        else if (folded.includes(needle)) inner.push(option);
    }
    return [...prefix, ...inner];
}
