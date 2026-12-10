#pragma once
// ---------------------------------------------------------------------------
// Minimal Xlib surface, declared by hand so the window builds WITHOUT the
// X11 development headers (this repo must compile from a bare g++). Only the
// functions and event layouts the CNNbuddy window actually uses are declared;
// they match the stable X11 C ABI, and we link against the system
// libX11.so.6. On a machine with libx11-dev installed the Makefile just
// links -lX11 instead — same ABI either way.
// ---------------------------------------------------------------------------
#include <cstdint>

namespace cnnbuddy {
namespace x11 {

extern "C" {

typedef struct _XDisplay Display;
typedef unsigned long XID;
typedef XID Window;
typedef XID Drawable;
typedef XID Atom;
typedef XID Time;
typedef unsigned long KeySym;
typedef struct _XGC* GC;

enum : long {
  KeyPressMask = 1L << 0,
  ButtonPressMask = 1L << 2,
  ButtonReleaseMask = 1L << 3,
  ExposureMask = 1L << 15,
  StructureNotifyMask = 1L << 17,
};
enum : int {
  KeyPress = 2,
  ButtonPress = 4,
  ButtonRelease = 5,
  Expose = 12,
  DestroyNotify = 17,
  ConfigureNotify = 22,
  ClientMessage = 33,
};
enum : unsigned long {
  XK_BackSpace = 0xFF08,
  XK_Tab = 0xFF09,
  XK_Return = 0xFF0D,
  XK_Escape = 0xFF1B,
  XK_space = 0x0020,
  XK_Left = 0xFF51,
  XK_Up = 0xFF52,
  XK_Right = 0xFF53,
  XK_Down = 0xFF54,
  XK_Delete = 0xFFFF,
  XK_Page_Up = 0xFF55,
  XK_Page_Down = 0xFF56,
  XK_Home = 0xFF50,
  XK_End = 0xFF57,
};

typedef struct {
  int type;
  unsigned long serial;
  int send_event;
  Display* display;
  Window window;
} XAnyEvent;

typedef struct {
  int type;
  unsigned long serial;
  int send_event;
  Display* display;
  Window window;
  Window root;
  Window subwindow;
  Time time;
  int x, y, x_root, y_root;
  unsigned int state;
  unsigned int keycode;
  int same_screen;
} XKeyEvent;

typedef struct {
  int type;
  unsigned long serial;
  int send_event;
  Display* display;
  Window window;
  Window root;
  Window subwindow;
  Time time;
  int x, y, x_root, y_root;
  unsigned int state;
  unsigned int button;
  int same_screen;
} XButtonEvent;

typedef struct {
  int type;
  unsigned long serial;
  int send_event;
  Display* display;
  Window window;
  int x, y;
  int width, height;
  int count;
} XExposeEvent;

typedef struct {
  int type;
  unsigned long serial;
  int send_event;
  Display* display;
  Window event;
  Window window;
  int x, y;
  int width, height;
  int border_width;
  Window above;
  int override_redirect;
} XConfigureEvent;

typedef struct {
  int type;
  unsigned long serial;
  int send_event;
  Display* display;
  Window window;
  Atom message_type;
  int format;
  union {
    char b[20];
    short s[10];
    long l[5];
  } data;
} XClientMessageEvent;

typedef union _XEvent {
  int type;
  XAnyEvent xany;
  XKeyEvent xkey;
  XButtonEvent xbutton;
  XExposeEvent xexpose;
  XConfigureEvent xconfigure;
  XClientMessageEvent xclient;
  long pad[24]; // must cover Xlib's own union size (192 bytes on LP64)
} XEvent;

typedef struct {
  short x, y;
} XPoint;

// --- functions (all real Xlib exports) -------------------------------------
Display* XOpenDisplay(const char* filename);
int XCloseDisplay(Display* dpy);
int XDefaultScreen(Display* dpy);
Window XRootWindow(Display* dpy, int screen_number);
Window XCreateSimpleWindow(Display* dpy, Window parent, int x, int y,
                           unsigned int width, unsigned int height,
                           unsigned int border_width,
                           unsigned long border_pixel, unsigned long background_pixel);
int XMapWindow(Display* dpy, Window w);
int XStoreName(Display* dpy, Window w, const char* name);
int XSelectInput(Display* dpy, Window w, long event_mask);
int XNextEvent(Display* dpy, XEvent* event_return);
int XPending(Display* dpy);
int XFlush(Display* dpy);
int XConnectionNumber(Display* dpy);
GC XCreateGC(Display* dpy, Drawable d, unsigned long valuemask, void* values);
int XFreeGC(Display* dpy, GC gc);
int XSetForeground(Display* dpy, GC gc, unsigned long foreground);
int XFillRectangle(Display* dpy, Drawable d, GC gc, int x, int y,
                   unsigned int width, unsigned int height);
int XDrawRectangle(Display* dpy, Drawable d, GC gc, int x, int y,
                   unsigned int width, unsigned int height);
int XDrawLine(Display* dpy, Drawable d, GC gc, int x1, int y1, int x2, int y2);
int XDrawPoints(Display* dpy, Drawable d, GC gc, XPoint* points, int npoints, int mode);
int XSetWMProtocols(Display* dpy, Window w, Atom* protocols, int count);
Atom XInternAtom(Display* dpy, const char* atom_name, int only_if_exists);
KeySym XLookupKeysym(XKeyEvent* event, int index);

} // extern "C"

} // namespace x11
} // namespace cnnbuddy
