import type { Metadata, Viewport } from "next";
import Masthead from "@/components/Masthead";
import "./globals.css";

export const metadata: Metadata = {
  title: "Padel Buddy",
  description: "Upload a padel match; get clips, highlights and player stats.",
  manifest: "/manifest.webmanifest",
  icons: { icon: "/icon.svg" },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#0a1240",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,600;0,700;0,800;1,700;1,800&family=Inter:wght@400;500;600;700&display=swap"
        />
      </head>
      <body>
        <Masthead />
        <div className="shell">
          <main>{children}</main>
        </div>
      </body>
    </html>
  );
}
