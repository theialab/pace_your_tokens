import type {Metadata} from 'next';

import {A11Provider} from '@/lib/a11/provider';

import './globals.css';

export const metadata: Metadata = {
    title: {default: 'Episodes — PacedNav', template: '%s — PacedNav'},
    description: 'Fog-of-war exploration episodes, read live from the A11 action server.',
};

/**
 * The page frame.
 *
 * No width here: the episode page is a fixed-viewport shell that fills the window, and the
 * index and play pages centre their own column.
 */
export default function RootLayout({children}: {children: React.ReactNode}) {
    return (
        <html lang="en">
            <body className="font-mono text-[13px] leading-relaxed antialiased">
                <A11Provider>{children}</A11Provider>
            </body>
        </html>
    );
}
