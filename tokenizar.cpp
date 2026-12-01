// Mileen 1.3: el tokenizador, ahora en C++ (50 a 100 veces más rápido).
//
// Hace EXACTAMENTE lo mismo que Tokenizador.codificar() de tokenizador.py:
//   1. Parte el texto en pedazos: " palabra" (con su espacio de adelante)
//      o espacios sueltos. Igual que la regla PEDAZOS de Python.
//   2. A cada pedazo le aplica las uniones (BPE) en el orden en que se
//      aprendieron.
//   3. Cambia cada pieza por su número. Si no la conoce: 0 (el <?>).
//
// Python no se usa aquí: lo único que hace Python es llamar a este programa.
//
// Compilar (Colab ya trae g++):
//     g++ -O2 -std=c++17 -o tokenizar tokenizar.cpp
// Usar:
//     ./tokenizar tokenizador.json texto.txt salida.bin
// salida.bin trae los tokens como números de 16 bits (uint16), uno tras otro.
//
// Cosas de C++ que vas a ver:
//   - std::vector<int>  = una lista de números (como list en Python).
//   - std::unordered_map = un diccionario (como dict en Python).
//   - std::u32string     = un texto donde cada letra es un número de 32 bits.
//                          Así "ñ" o "é" cuentan como UNA letra, igual que
//                          en Python.
//   - const &            = "préstame esto sin copiarlo" (más rápido).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using std::string;
using std::u32string;
using std::vector;

// ---------------------------------------------------------------- UTF-8
// Los archivos vienen en UTF-8: una letra puede ocupar de 1 a 4 bytes.
// Esto convierte los bytes en letras (números de 32 bits).
u32string utf8_a_letras(const string& bytes) {
    u32string letras;
    letras.reserve(bytes.size());
    size_t i = 0;
    while (i < bytes.size()) {
        unsigned char b = bytes[i];
        char32_t c;
        int extra;
        if (b < 0x80)      { c = b;        extra = 0; }  // 0xxxxxxx
        else if (b < 0xE0) { c = b & 0x1F; extra = 1; }  // 110xxxxx
        else if (b < 0xF0) { c = b & 0x0F; extra = 2; }  // 1110xxxx
        else               { c = b & 0x07; extra = 3; }  // 11110xxx
        for (int k = 1; k <= extra && i + k < bytes.size(); k++)
            c = (c << 6) | (bytes[i + k] & 0x3F);
        letras.push_back(c);
        i += extra + 1;
    }
    return letras;
}

// --------------------------------------------- ¿es espacio? (como Python)
// Estas son exactamente las 29 letras que Python cuenta como \s.
bool es_espacio(char32_t c) {
    if (c == 0x20 || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F))
        return true;
    switch (c) {
        case 0x85: case 0xA0: case 0x1680: case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000:
            return true;
    }
    return c >= 0x2000 && c <= 0x200A;
}

// --------------------------------------------------- leer tokenizador.json
// Un lector de JSON chiquito, solo para lo que trae tokenizador.json:
// {"vocabulario": ["...", ...], "uniones": [["a", "b"], ...]}
struct LectorJSON {
    const string& s;
    size_t i = 0;
    explicit LectorJSON(const string& texto) : s(texto) {}

    void saltar_espacios() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r'
                                || s[i] == '\t'))
            i++;
    }
    void esperar(char c) {
        saltar_espacios();
        if (i >= s.size() || s[i] != c)
            throw std::runtime_error(string("JSON: esperaba ") + c);
        i++;
    }
    bool siguiente_es(char c) { saltar_espacios(); return i < s.size() && s[i] == c; }

    unsigned leer_hex4() {
        unsigned v = std::stoul(s.substr(i, 4), nullptr, 16);
        i += 4;
        return v;
    }

    // Lee "texto" con sus escapes (\n, \", é...) y lo regresa en letras.
    u32string leer_texto() {
        esperar('"');
        string bytes;
        u32string letras;
        auto pasar_bytes = [&]() {
            letras += utf8_a_letras(bytes);
            bytes.clear();
        };
        while (s[i] != '"') {
            if (s[i] != '\\') { bytes += s[i++]; continue; }
            pasar_bytes();
            char e = s[i + 1];
            i += 2;
            switch (e) {
                case 'n': letras += U'\n'; break;
                case 't': letras += U'\t'; break;
                case 'r': letras += U'\r'; break;
                case 'b': letras += U'\b'; break;
                case 'f': letras += U'\f'; break;
                case 'u': {
                    char32_t c = leer_hex4();
                    // Letras fuera del plano básico vienen en dos partes.
                    if (c >= 0xD800 && c <= 0xDBFF && s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2;
                        char32_t bajo = leer_hex4();
                        c = 0x10000 + ((c - 0xD800) << 10) + (bajo - 0xDC00);
                    }
                    letras += c;
                    break;
                }
                default: letras += (char32_t)e;  // \" \\ \/
            }
        }
        pasar_bytes();
        i++;  // la comilla de cierre
        return letras;
    }
};

// Hash para usar u32string y parejas de números como llave de diccionario.
struct HashPareja {
    size_t operator()(uint64_t x) const { return std::hash<uint64_t>()(x); }
};
static uint64_t pareja(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }

// ----------------------------------------------------------- el tokenizador
struct Tokenizador {
    // pieza (texto) -> número. Si una pieza sale dos veces en el vocabulario,
    // gana la última (igual que el dict de Python).
    std::unordered_map<u32string, int> ids;
    // (a, b) -> lista de (orden en que se aprendió, resultado)
    std::unordered_map<uint64_t, vector<std::pair<int, int>>, HashPareja> uniones;
    // Memoria: cada palabra se corta una sola vez (un libro repite mucho).
    std::unordered_map<u32string, vector<int>> memoria;

    void cargar(const string& ruta) {
        std::ifstream f(ruta, std::ios::binary);
        if (!f) throw std::runtime_error("No pude abrir " + ruta);
        std::stringstream ss;
        ss << f.rdbuf();
        string texto = ss.str();
        LectorJSON j(texto);
        vector<u32string> vocabulario;
        vector<std::pair<u32string, u32string>> lista_uniones;

        j.esperar('{');
        while (!j.siguiente_es('}')) {
            u32string llave = j.leer_texto();
            j.esperar(':');
            j.esperar('[');
            bool es_vocab = (llave == U"vocabulario");
            while (!j.siguiente_es(']')) {
                if (es_vocab) {
                    vocabulario.push_back(j.leer_texto());
                } else {
                    j.esperar('[');
                    u32string a = j.leer_texto();
                    j.esperar(',');
                    u32string b = j.leer_texto();
                    j.esperar(']');
                    lista_uniones.push_back({a, b});
                }
                if (j.siguiente_es(',')) j.i++;
            }
            j.esperar(']');
            if (j.siguiente_es(',')) j.i++;
        }
        for (size_t k = 0; k < vocabulario.size(); k++) ids[vocabulario[k]] = (int)k;
        for (size_t orden = 0; orden < lista_uniones.size(); orden++) {
            auto& [a, b] = lista_uniones[orden];
            int ia = numero(a), ib = numero(b), r = numero(a + b);
            uniones[pareja(ia, ib)].push_back({(int)orden, r});
        }
    }

    // Número de una pieza; si no está en el vocabulario, -1.
    int numero(const u32string& pieza) const {
        auto it = ids.find(pieza);
        return it == ids.end() ? -1 : it->second;
    }

    // Corta UN pedazo en piezas, aplicando las uniones en orden.
    //
    // Python prueba las ~2000 uniones una por una con cada palabra. Aquí
    // buscamos directo cuál es la siguiente unión que SÍ aparece (la de menor
    // orden), la aplicamos de izquierda a derecha y seguimos desde ahí.
    // Da exactamente el mismo resultado, pero sin probar las que no aparecen.
    vector<int> cortar(const u32string& pedazo) {
        vector<int> piezas;
        piezas.reserve(pedazo.size());
        for (char32_t c : pedazo) piezas.push_back(numero(u32string(1, c)));
        int desde = 0;  // las uniones anteriores a esta ya se aplicaron
        while (piezas.size() > 1) {
            int mejor = -1, resultado = -1, a = -1, b = -1;
            for (size_t k = 0; k + 1 < piezas.size(); k++) {
                if (piezas[k] < 0 || piezas[k + 1] < 0) continue;  // letra rara
                auto it = uniones.find(pareja(piezas[k], piezas[k + 1]));
                if (it == uniones.end()) continue;
                for (auto& [orden, r] : it->second)
                    if (orden >= desde && (mejor == -1 || orden < mejor)) {
                        mejor = orden;
                        resultado = r;
                        a = piezas[k];
                        b = piezas[k + 1];
                    }
            }
            if (mejor == -1) break;  // ya no hay nada que juntar
            // Aplicar esa unión de izquierda a derecha (igual que _unir).
            vector<int> nuevas;
            nuevas.reserve(piezas.size());
            for (size_t k = 0; k < piezas.size();) {
                if (k + 1 < piezas.size() && piezas[k] == a && piezas[k + 1] == b) {
                    nuevas.push_back(resultado);
                    k += 2;
                } else {
                    nuevas.push_back(piezas[k++]);
                }
            }
            piezas.swap(nuevas);
            desde = mejor + 1;
        }
        for (int& p : piezas) if (p < 0) p = 0;  // desconocida -> <?>
        return piezas;
    }

    // Texto completo -> tokens. Primero lo parte en pedazos como Python:
    // " ?[^\s]+|\s+"
    void codificar(const u32string& texto, vector<uint16_t>& salida) {
        size_t i = 0, n = texto.size();
        while (i < n) {
            size_t inicio = i;
            bool espacio_y_palabra = texto[i] == U' ' && i + 1 < n && !es_espacio(texto[i + 1]);
            if (espacio_y_palabra || !es_espacio(texto[i])) {
                if (espacio_y_palabra) i++;          // el espacio de adelante
                while (i < n && !es_espacio(texto[i])) i++;
            } else {
                while (i < n && es_espacio(texto[i])) i++;  // puros espacios
            }
            u32string pedazo = texto.substr(inicio, i - inicio);
            auto it = memoria.find(pedazo);
            if (it == memoria.end()) it = memoria.emplace(pedazo, cortar(pedazo)).first;
            for (int t : it->second) salida.push_back((uint16_t)t);
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Uso: tokenizar tokenizador.json texto.txt salida.bin\n";
        return 1;
    }
    try {
        Tokenizador tok;
        tok.cargar(argv[1]);

        std::ifstream entrada(argv[2], std::ios::binary);
        if (!entrada) throw std::runtime_error(string("No pude abrir ") + argv[2]);
        std::ofstream salida(argv[3], std::ios::binary);

        // Se lee por pedazos de ~16 MB para no llenar la RAM. Cada pedazo se
        // corta justo antes de un " palabra", igual que en entrenar_jarvis.py,
        // para que el resultado sea idéntico a hacerlo todo de una vez.
        const char* paso_env = std::getenv("MILEEN_PASO");  // solo para pruebas
        const size_t PASO = paso_env ? std::stoul(paso_env) : (16u << 20);
        string resto, bloque(PASO, '\0');
        size_t total = 0;
        vector<uint16_t> tokens;
        while (true) {
            entrada.read(&bloque[0], PASO);
            size_t leidos = entrada.gcount();
            string bytes = resto + bloque.substr(0, leidos);
            resto.clear();
            bool fin = leidos < PASO;
            if (!fin) {
                // Buscar de atrás para adelante: algo, espacio, algo.
                size_t corte = string::npos;
                for (size_t k = bytes.size() - 2; k > 0; k--) {
                    unsigned char x = bytes[k - 1], y = bytes[k + 1];
                    if (bytes[k] == ' ' && x > ' ' && y > ' ' && x < 0x80 && y < 0x80) {
                        corte = k;
                        break;
                    }
                }
                if (corte != string::npos) {
                    resto = bytes.substr(corte);
                    bytes.resize(corte);
                }
            }
            tokens.clear();
            tok.codificar(utf8_a_letras(bytes), tokens);
            salida.write((const char*)tokens.data(), tokens.size() * sizeof(uint16_t));
            total += tokens.size();
            if (fin) break;
        }
        std::cout << total << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
