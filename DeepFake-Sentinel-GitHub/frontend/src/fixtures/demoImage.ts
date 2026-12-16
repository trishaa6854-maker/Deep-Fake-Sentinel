const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#18221a"/><stop offset="1" stop-color="#344a37"/>
</linearGradient></defs>
<rect width="800" height="600" fill="url(#g)"/>
<circle cx="400" cy="270" r="110" fill="#829b84"/>
<rect x="300" y="390" width="200" height="210" rx="40" fill="#58705a"/>
<text x="400" y="580" text-anchor="middle" fill="#dce8dc" font-family="sans-serif" font-size="22">Placeholder image</text>
</svg>`

export const demoImageUrl = 'data:image/svg+xml;utf8,' + encodeURIComponent(svg)