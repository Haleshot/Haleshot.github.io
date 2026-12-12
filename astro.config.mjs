// @ts-check
import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";
import { unified } from "@astrojs/markdown-remark";
import sitemap from "@astrojs/sitemap";
import react from "@astrojs/react";
import tailwindcss from "@tailwindcss/vite";
import remarkToc from "remark-toc";
import remarkCollapse from "remark-collapse";
import { remarkLazyLoadImages } from "./src/utils/remarkLazyLoadImages.mjs";
import { SITE } from "./src/config";
import { AstroPWAIntegration as AstroPWA } from "@vite-pwa/astro";

/**
 * Astro's sitemap typings currently narrow `changefreq` more aggressively than
 * plain string inference in JS config files. Keep the runtime values explicit
 * and cast once at the boundary.
 * @param {"always" | "hourly" | "daily" | "weekly" | "monthly" | "yearly" | "never"} value
 */
const asChangefreq = (value) => /** @type {any} */ (value);

// https://astro.build/config
export default defineConfig({
  site: SITE.website,
  trailingSlash: "ignore",
  compressHTML: true,
  markdown: {
    processor: unified({
      remarkPlugins: [
        remarkToc,
        // @ts-ignore - TypeScript has issues with remark plugin tuple syntax
        [remarkCollapse, { test: "Table of contents" }],
        remarkLazyLoadImages
      ],
    }),
    shikiConfig: {
      // For more themes, visit https://shiki.style/themes
      themes: { light: "min-light", dark: "night-owl" },
      wrap: true,
    },
  },
  integrations: [
    mdx(),
    sitemap({
      filter: (page) => {
        // Always exclude archives if not showing them
        if (!SITE.showArchives && page.endsWith("/archives")) return false;
        
        // Optionally exclude tag pages to reduce sitemap bloat
        // Uncomment the following line to exclude all tag pages:
        // if (page.includes("/tags/")) return false;
        
        return true;
      },
      serialize: (item) => {
        // Remove trailing slash from URL if present (except for root)
        if (item.url.endsWith('/') && item.url !== SITE.website + '/') {
          item.url = item.url.slice(0, -1);
        }
        
        const url = item.url;
        
        // Set defaults
        item.changefreq = asChangefreq("monthly");
        item.priority = 0.5;
        
        // Homepage - highest priority, frequent updates
        if (url === SITE.website || url === SITE.website + '/') {
          item.priority = 1.0;
          item.changefreq = asChangefreq("daily");
          item.lastmod = new Date().toISOString();
        }
        // Main section pages
        else if (url.endsWith('/posts') || url.endsWith('/about') || url.endsWith('/search')) {
          item.priority = 0.9;
          item.changefreq = asChangefreq("weekly");
        }
        // Recent blog posts (2024-2025)
        else if (url.includes('/posts/2025') || url.includes('/posts/2024')) {
          item.priority = 0.8;
          item.changefreq = asChangefreq("weekly");
        }
        // Somewhat recent posts (2020-2023)
        else if (url.includes('/posts/2023') || url.includes('/posts/2022') || 
                 url.includes('/posts/2021') || url.includes('/posts/2020')) {
          item.priority = 0.6;
          item.changefreq = asChangefreq("monthly");
        }
        // Older posts (2010-2019)
        else if (url.includes('/posts/201')) {
          item.priority = 0.4;
          item.changefreq = asChangefreq("yearly");
        }
        // Tag pages - low priority
        else if (url.includes('/tags/')) {
          item.priority = 0.1;
          item.changefreq = asChangefreq("yearly");
        }
        // Pagination pages
        else if (url.match(/\/page\/\d+$/)) {
          item.priority = 0.4;
          item.changefreq = asChangefreq("weekly");
        }
        
        // Note: lastmod dates for individual posts would need to be set
        // from the actual post data, which requires more complex integration
        
        return /** @type {import("@astrojs/sitemap").SitemapItem} */ (item);
      }
    }),
    react(),
    AstroPWA({
      registerType: "autoUpdate",
      includeAssets: ["haleshot-favicon.ico", "srihari-avatar.png"],
      manifest: {
        name: "Srihari Thyagarajan",
        short_name: "Haleshot",
        description: "Technical Writer at Deepnote, ex-marimo. I build with and write about notebooks and developer tools, and help run SciPy India.",
        theme_color: "#006cac",
        background_color: "#fdfdfd",
        display: "standalone",
        orientation: "portrait",
        scope: "/",
        start_url: "/",
        icons: [
          {
            src: "haleshot-favicon.ico",
            sizes: "48x48",
            type: "image/x-icon",
          },
          {
            src: "srihari-avatar.png",
            sizes: "192x192",
            type: "image/jpeg",
            purpose: "any",
          },
          {
            src: "srihari-avatar.png",
            sizes: "512x512",
            type: "image/jpeg",
            purpose: "any maskable",
          },
        ],
      },
      generateSW: {
        navigateFallback: "/404",
        globPatterns: ["**/*.{css,js,html,svg,woff,woff2,ttf,eot,ico}"],
      globIgnores: ["images/**"],
        runtimeCaching: [
          {
            urlPattern: /^https:\/\/fonts\.googleapis\.com\/.*/i,
            handler: "CacheFirst",
            options: {
              cacheName: "google-fonts-cache",
              expiration: {
                maxEntries: 10,
                maxAgeSeconds: 60 * 60 * 24 * 365, // 1 year
              },
              cacheableResponse: {
                statuses: [0, 200],
              },
            },
          },
          {
            urlPattern: /\.(?:png|jpg|jpeg|svg|gif|webp)$/,
            handler: "CacheFirst",
            options: {
              cacheName: "images-cache",
              expiration: {
                maxEntries: 100,
                maxAgeSeconds: 60 * 60 * 24 * 30, // 30 days
              },
            },
          },
        ],
      },
      devOptions: {
        enabled: true,
        suppressWarnings: true,
        navigateFallbackAllowlist: [/^\//],
      },
      experimental: {
        directoryAndTrailingSlashHandler: true,
      },
    }),
  ],
  vite: {
    resolve: {
      alias: {
        "@": "/src",
      },
    },
    plugins: [tailwindcss()],
    build: {
      cssTarget: ["chrome111", "edge111", "firefox114", "safari16.4", "ios16.4"],
    },
    optimizeDeps: {
      exclude: ["@resvg/resvg-js"],
    },
  },
});
