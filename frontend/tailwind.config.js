/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    './index.html',
    './src/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        paper: '#F8F7F4',
        surface: '#FFFFFF',
        stoneLine: '#E7E5E0',
        ink: '#18181B',
        muted: '#64748B',
        night: {
          DEFAULT: '#0C1116',
          surface: '#141B22',
          elevated: '#1B2530',
          border: '#24303B',
          ink: '#F4F4F5',
          muted: '#94A3B8',
        },
        tealfold: {
          DEFAULT: '#0F766E',
          hover: '#115E59',
          soft: '#CCFBF1',
          bright: '#2DD4BF',
        },
        terracotta: {
          DEFAULT: '#C2410C',
          soft: '#FFEDD5',
          bright: '#FB923C',
        },
      },
      fontFamily: {
        sans: [
          'Inter',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'Roboto',
          'sans-serif',
        ],
      },
      boxShadow: {
        card: '0 1px 2px rgba(24, 24, 27, 0.05), 0 1px 3px rgba(24, 24, 27, 0.04)',
        sheet: '0 -8px 30px rgba(0, 0, 0, 0.14)',
      },
    },
  },
  plugins: [],
};
