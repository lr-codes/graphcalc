//! Lexer y parser de descenso recursivo para expresiones matemáticas.
//!
//! Soporta operadores (`+`, `-`, `*`, `/`, `^`, negación unaria),
//! multiplicación implícita (`2x`, `x sin(y)`, `(x+1)(x-1)`),
//! funciones matemáticas estándar, constantes (`pi`, `e`), variables
//! (`x`, `y`, `z`, `t`, `u`, `v`) y parámetros dinámicos (`a`, `b`, `c`, ...).

use std::f64::consts::{E, PI};
use std::fmt;

/// Variables espaciales y paramétricas integradas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Var {
    X,
    Y,
    Z,
    T,
    U,
    V,
}

/// Operadores binarios soportados.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Operadores unarios soportados.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
}

/// Funciones matemáticas integradas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Func {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Exp,
    Ln,
    Log10,
    Sqrt,
    Abs,
}

impl Func {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "tan" => Some(Self::Tan),
            "asin" => Some(Self::Asin),
            "acos" => Some(Self::Acos),
            "atan" => Some(Self::Atan),
            "sinh" => Some(Self::Sinh),
            "cosh" => Some(Self::Cosh),
            "tanh" => Some(Self::Tanh),
            "exp" => Some(Self::Exp),
            "ln" => Some(Self::Ln),
            "log10" => Some(Self::Log10),
            "sqrt" => Some(Self::Sqrt),
            "abs" => Some(Self::Abs),
            _ => None,
        }
    }
}

/// Nodo del árbol de sintaxis abstracta (AST).
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Number(f64),
    Var(Var),
    Param(String),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Call(Func, Box<Expr>),
}

/// Error de tokenización o análisis sintáctico.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub position: usize,
}

impl ParseError {
    fn new(position: usize, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            position,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Error de sintaxis en posición {}: {}",
            self.position, self.message
        )
    }
}

impl std::error::Error for ParseError {}

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
struct Token {
    kind: TokenKind,
    pos: usize,
}

fn tokenize(input: &str) -> Result<Vec<Token>, ParseError> {
    let mut tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }

        let start = i;
        match ch {
            '+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    pos: start,
                });
                i += 1;
            }
            '-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    pos: start,
                });
                i += 1;
            }
            '*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    pos: start,
                });
                i += 1;
            }
            '/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    pos: start,
                });
                i += 1;
            }
            '^' => {
                tokens.push(Token {
                    kind: TokenKind::Caret,
                    pos: start,
                });
                i += 1;
            }
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    pos: start,
                });
                i += 1;
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    pos: start,
                });
                i += 1;
            }
            'π' => {
                tokens.push(Token {
                    kind: TokenKind::Ident("pi".to_string()),
                    pos: start,
                });
                i += ch.len_utf8();
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut seen_dot = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b.is_ascii_digit() {
                        i += 1;
                    } else if b == b'.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else {
                        break;
                    }
                }

                // Notación científica opcional solo si tras 'e'/'E' vienen dígitos
                // (permite escribir `2e` como multiplicación implícita `2 * e`).
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let mut exp_i = i + 1;
                    if exp_i < bytes.len() && (bytes[exp_i] == b'+' || bytes[exp_i] == b'-') {
                        exp_i += 1;
                    }
                    if exp_i < bytes.len() && bytes[exp_i].is_ascii_digit() {
                        i = exp_i;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                }

                let slice = &input[start..i];
                let num = slice.parse::<f64>().map_err(|_| {
                    ParseError::new(start, format!("número inválido '{slice}'"))
                })?;
                tokens.push(Token {
                    kind: TokenKind::Number(num),
                    pos: start,
                });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                let ident = input[start..i].to_string();
                tokens.push(Token {
                    kind: TokenKind::Ident(ident),
                    pos: start,
                });
            }
            other => {
                return Err(ParseError::new(
                    start,
                    format!("carácter inesperado '{other}'"),
                ));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        pos: input.len(),
    });
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    cursor: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, cursor: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.cursor]
    }

    fn advance(&mut self) -> &Token {
        let tok = &self.tokens[self.cursor];
        if self.cursor + 1 < self.tokens.len() {
            self.cursor += 1;
        }
        tok
    }

    fn can_start_implicit_mul(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Number(_) | TokenKind::Ident(_) | TokenKind::LParen
        )
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_add_sub()
    }

    fn parse_add_sub(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.parse_mul_div()?;
        loop {
            match self.peek().kind {
                TokenKind::Plus => {
                    self.advance();
                    let right = self.parse_mul_div()?;
                    left = Expr::Binary(BinOp::Add, Box::new(left), Box::new(right));
                }
                TokenKind::Minus => {
                    self.advance();
                    let right = self.parse_mul_div()?;
                    left = Expr::Binary(BinOp::Sub, Box::new(left), Box::new(right));
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_mul_div(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.parse_unary()?;
        loop {
            match self.peek().kind {
                TokenKind::Star => {
                    self.advance();
                    let right = self.parse_unary()?;
                    left = Expr::Binary(BinOp::Mul, Box::new(left), Box::new(right));
                }
                TokenKind::Slash => {
                    self.advance();
                    let right = self.parse_unary()?;
                    left = Expr::Binary(BinOp::Div, Box::new(left), Box::new(right));
                }
                _ if self.can_start_implicit_mul() => {
                    let right = self.parse_power()?;
                    left = Expr::Binary(BinOp::Mul, Box::new(left), Box::new(right));
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        match self.peek().kind {
            TokenKind::Minus => {
                self.advance();
                let inner = self.parse_unary()?;
                Ok(Expr::Unary(UnaryOp::Neg, Box::new(inner)))
            }
            TokenKind::Plus => {
                self.advance();
                self.parse_unary()
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr, ParseError> {
        let base = self.parse_primary()?;
        if matches!(self.peek().kind, TokenKind::Caret) {
            self.advance();
            // Asociativo por la derecha: 2^3^2 == 2^(3^2), 2^-3 == 2^(-3)
            let exp = self.parse_unary()?;
            Ok(Expr::Binary(BinOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Number(n) => {
                self.advance();
                Ok(Expr::Number(n))
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr()?;
                if !matches!(self.peek().kind, TokenKind::RParen) {
                    return Err(ParseError::new(
                        self.peek().pos,
                        "se esperaba ')' para cerrar paréntesis",
                    ));
                }
                self.advance();
                Ok(expr)
            }
            TokenKind::Ident(name) => {
                self.advance();
                if let Some(func) = Func::from_name(&name) {
                    if !matches!(self.peek().kind, TokenKind::LParen) {
                        return Err(ParseError::new(
                            self.peek().pos,
                            format!("se esperaba '(' tras la función '{name}'"),
                        ));
                    }
                    self.advance();
                    let arg = self.parse_expr()?;
                    if !matches!(self.peek().kind, TokenKind::RParen) {
                        return Err(ParseError::new(
                            self.peek().pos,
                            format!("se esperaba ')' tras el argumento de '{name}'"),
                        ));
                    }
                    self.advance();
                    return Ok(Expr::Call(func, Box::new(arg)));
                }

                // Constantes conocidas
                match name.as_str() {
                    "pi" => return Ok(Expr::Number(PI)),
                    "e" => return Ok(Expr::Number(E)),
                    "x" => return Ok(Expr::Var(Var::X)),
                    "y" => return Ok(Expr::Var(Var::Y)),
                    "z" => return Ok(Expr::Var(Var::Z)),
                    "t" => return Ok(Expr::Var(Var::T)),
                    "u" => return Ok(Expr::Var(Var::U)),
                    "v" => return Ok(Expr::Var(Var::V)),
                    _ => {}
                }

                // Si no es función, constante ni variable, es un parámetro dinámico (slider)
                Ok(Expr::Param(name))
            }
            TokenKind::Eof => Err(ParseError::new(
                tok.pos,
                "fin inesperado de la expresión",
            )),
            _ => Err(ParseError::new(
                tok.pos,
                "se esperaba un número, variable, función o '('",
            )),
        }
    }
}

/// Parsea una cadena de texto en un árbol de sintaxis abstracta (`Expr`).
pub fn parse(input: &str) -> Result<Expr, ParseError> {
    let tokens = tokenize(input)?;
    let mut parser = Parser::new(tokens);
    let expr = parser.parse_expr()?;
    if !matches!(parser.peek().kind, TokenKind::Eof) {
        return Err(ParseError::new(
            parser.peek().pos,
            "tokens sobrantes al final de la expresión",
        ));
    }
    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_implicit_multiplication_and_precedence() {
        let ast = parse("2x^2 + 3x sin(y)").unwrap();
        let expected = Expr::Binary(
            BinOp::Add,
            Box::new(Expr::Binary(
                BinOp::Mul,
                Box::new(Expr::Number(2.0)),
                Box::new(Expr::Binary(
                    BinOp::Pow,
                    Box::new(Expr::Var(Var::X)),
                    Box::new(Expr::Number(2.0)),
                )),
            )),
            Box::new(Expr::Binary(
                BinOp::Mul,
                Box::new(Expr::Binary(
                    BinOp::Mul,
                    Box::new(Expr::Number(3.0)),
                    Box::new(Expr::Var(Var::X)),
                )),
                Box::new(Expr::Call(Func::Sin, Box::new(Expr::Var(Var::Y)))),
            )),
        );
        assert_eq!(ast, expected);
    }

    #[test]
    fn parses_right_associative_power_and_unary_minus() {
        // -x^2 == -(x^2)
        let ast = parse("-x^2").unwrap();
        assert_eq!(
            ast,
            Expr::Unary(
                UnaryOp::Neg,
                Box::new(Expr::Binary(
                    BinOp::Pow,
                    Box::new(Expr::Var(Var::X)),
                    Box::new(Expr::Number(2.0)),
                ))
            )
        );

        // 2^3^2 == 2^(3^2)
        let ast2 = parse("2^3^2").unwrap();
        assert_eq!(
            ast2,
            Expr::Binary(
                BinOp::Pow,
                Box::new(Expr::Number(2.0)),
                Box::new(Expr::Binary(
                    BinOp::Pow,
                    Box::new(Expr::Number(3.0)),
                    Box::new(Expr::Number(2.0)),
                ))
            )
        );
    }

    #[test]
    fn parses_scientific_notation_and_e_constant() {
        assert_eq!(parse("1.5e-3").unwrap(), Expr::Number(1.5e-3));
        assert_eq!(
            parse("2e").unwrap(),
            Expr::Binary(
                BinOp::Mul,
                Box::new(Expr::Number(2.0)),
                Box::new(Expr::Number(E)),
            )
        );
    }

    #[test]
    fn reports_syntax_errors() {
        assert!(parse("").is_err());
        assert!(parse("sin x").is_err());
        assert!(parse("(x + 1").is_err());
        assert!(parse("x + 1)").is_err());
        assert!(parse("x @ y").is_err());
    }
}
