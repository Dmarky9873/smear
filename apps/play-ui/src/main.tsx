import React from "react";
import ReactDOM from "react-dom/client";

import "@fontsource/nunito-sans/latin-400.css";
import "@fontsource/nunito-sans/latin-600.css";
import "@fontsource/nunito-sans/latin-700.css";
import "@fontsource/nunito-sans/latin-800.css";

import App from "./App";
import "./styles.css";
import "./styles/cozy.css";
import "./styles/tokens.css";
import "./styles/forms.css";
import "./styles/table.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
