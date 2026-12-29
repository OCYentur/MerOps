# Booking rules

1. A standard booking is 30 minutes. Product demos and workshops are 60 minutes.
2. The default working window is 09:00-17:00 Canada Eastern Time (EDT).
3. A slot may only be booked when `check_availability` reports it free. The
   agent must not create a booking on an unverified slot.
4. The attendee address is required - it is where the confirmation goes.
5. The confirmation email must contain: product or topic, date, start and end
   time with the timezone, and the event link if one exists.
6. A booking may be cancelled by the user. Cancellations always need an
   explicit request naming the booking.
7. The booking title must contain the booking reason followed by the
   customer's first and last name, e.g.
   `Product demo - Meridian Espresso Machine E1 - Taylor Torres`.
   `create_booking` appends the customer name automatically when it is known.

## Time handling

Always state the timezone in the answer, because the user and the calendar do
not necessarily share one. Use `now` to establish the current date rather than
guessing it, and prefer an explicit date (`2026-03-04`) over "next Tuesday".
