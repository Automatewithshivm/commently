import { defineConfig } from "plasmo"

export default defineConfig({
  manifest: {
    host_permissions: [
      "https://www.linkedin.com/*",
      "http://localhost/*",
      "http://127.0.0.1/*",
      "https://api.openai.com/*"
    ],
    permissions: ["storage", "tabs", "scripting"]
  }
})
