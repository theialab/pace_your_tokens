/**
 * The `/play/<method>` route: launch one episode of a release method and watch it live.
 */

import type {Metadata} from 'next';

import {LivePlay} from '@/components/LivePlay';

interface Props {
    params: Promise<{method: string}>;
}

export async function generateMetadata({params}: Props): Promise<Metadata> {
    return {title: `Live, ${(await params).method}`};
}

export default async function PlayPage({params}: Props) {
    return <LivePlay method={(await params).method} />;
}
