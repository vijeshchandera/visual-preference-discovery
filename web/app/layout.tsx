import type { Metadata } from "next";
import { Fraunces, Geist } from "next/font/google";
import "./globals.css";

const sans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const serif = Fraunces({ variable: "--font-fraunces", subsets: ["latin"] });

const title = "Visual Preference Discovery: taste learned from yes and no";
const description =
  "A working demo that learns what furniture and lighting a person likes from a short run of yes/no answers, then ranks 3,590 pieces to match.";

export const metadata: Metadata = {
  metadataBase: new URL("https://visual-preference-discovery.vercel.app"),
  title,
  description,
  openGraph: {
    type: "website",
    url: "/",
    siteName: "Visual Preference Discovery",
    title,
    description,
    images: [{ url: "/og.png", width: 1200, height: 630, alt: "Visual Preference Discovery: taste learned from yes and no" }],
  },
  twitter: { card: "summary_large_image", title, description, images: ["/og.png"] },
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${sans.variable} ${serif.variable} h-full antialiased`}>
      <body className="min-h-full">{children}</body>
    </html>
  );
}
