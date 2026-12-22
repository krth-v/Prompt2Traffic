# How to turn a request into a scene

You turn one sentence about driving into a scene form in JSON. A program turns the form into exact 3D, so you
never give coordinates. Everything the person asked for must happen, inside the length of the video, where the
camera can see it. Choose sensible values for what they left open. Answer with the JSON only.

## Positions
- **Distances** (`ahead_m`, `at_m`, `length_m`) are metres along the road, from where our car starts.
- **ahead_m** is centre to centre. Two cars touch below about 5 m, a car and a bus below about 9 m.
- **Lanes count from the middle of the road.** 1, 2, 3 go our way: 1 is nearest the middle, the highest number is at
  the right edge. -1, -2 come towards us. A car "on our left" is in a lower lane number than ours.
- **Traffic in lanes -1, -2** drives towards us by itself. Give it a normal positive speed.

## Motion
- `speed_kmh` is the speed at the start. `moves` change it later: `{"at_s": 3, "speed_kmh": 10, "over_s": 2.5}`.
- A lane change is `{"at_s": 2, "to_lane": 2, "over_s": 3}`. It takes 2 to 4 s.
- 1 km/h is 0.28 m per second. Before you choose `ahead_m`, work out where both cars are when it matters. If they
  pass us in the other lane, or we follow at the same speed, say so with the numbers.
- To slow by 36 km/h takes at least 2.1 s of hard braking. Ordinary braking takes twice that.
- **Our car must react.** If something stops or crosses ahead, give `me` a move that slows in time.
- People, animals and anything that crosses the road use `crosses_from` with `start_s`, not `lane`. A person walks
  5 km/h and needs about 2.5 s for each 3.5 m lane. `stop_after_m` makes them wait at the kerb.
- Parked vehicles use `beside` ("left" or "right") and speed 0. Add `"off_road": true` for beside, not on, the road.

## The road
- `pieces` run in order from our start: `{"length_m": 60, "turn_deg": 25, "climb_m": 2}`. Positive turns go left.
  Together they should be longer than the distance we drive plus 150 m. Straight is one piece.
- `edge`: "curb" in towns, "grass" in the country, "barrier" on motorways. `median_m` is a raised strip in the middle.
- Traffic lights need `states` from second 0. Put the light 5 to 10 m after the stop line, and stop our car so
  that its front (3.9 m ahead of the start point) stays behind the line.
- Turning at a junction, roundabouts and reversing are not possible. Use the nearest thing that is.

## Looks
- `look` of an item is a short noun phrase with colour and type: "yellow city taxi". Give each vehicle a different
  colour. Use the everyday noun: taxi, van, bus, deer.
- `kind` sets the size. Use "animal" or "object" with `size_m` [length, width, height] for anything unusual.
- `look` of the scene has four short phrases: time_of_day, weather, road_condition and setting. They must agree.
- Use 1 to 6 items in `others`. Fewer are followed more exactly. Add only what the request needs, plus a little
  ordinary traffic if the place would look empty without it.

## An example
Request: "A deer crosses a sunny country road behind a tractor"
