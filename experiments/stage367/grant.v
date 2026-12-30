// Metadata only. The external request store owns DEPTH entries and writes at tail.
module top #(parameter POLICY=0, parameter LG=4)(
 input clk,reset,push,flush,expired,grant_ready,
 output ready,grant_valid,output [3:0] width,used,
 output reg [LG-1:0] head,tail,output reg [LG:0] count);
 localparam CAP = (POLICY==0 || POLICY==2) ? 4 : 8;
 wire fixed_size = POLICY<2;
 wire enough = count>=CAP;
 wire offer = count!=0 && (enough || flush || (!fixed_size && (POLICY!=4 || expired)));
 wire [3:0] adaptive = enough ? CAP : count>=4 ? 4 : count>=2 ? 2 : 1;
 wire [3:0] proposed = fixed_size ? CAP : adaptive;
 wire [3:0] actual = count<proposed ? count[3:0] : proposed;
 reg pending;
 reg [3:0] saved_width,saved_used;
 assign grant_valid = !reset && (pending || offer);
 assign width = pending ? saved_width : proposed;
 assign used = pending ? saved_used : actual;
 wire pop = grant_valid && grant_ready;
 assign ready = !reset && count<(1<<LG);
 wire enqueue = push && ready;
 always @(posedge clk) begin
   if(reset) begin
     count<=0; head<=0; tail<=0; pending<=0;
   end else begin
     pending<=grant_valid && !grant_ready;
     if(grant_valid && !grant_ready && !pending) begin
       saved_width<=proposed; saved_used<=actual;
     end
     if(pop) head<=head+used;
     if(enqueue) tail<=tail+1;
     count<=count+enqueue-(pop ? used : 0);
   end
 end
endmodule
